// Inkling2 rel-attention for sm75, vLLM-facing (MODE_OUT_LSE, prefill, split=1).
//
// Mirrors the port's Triton `_rel_attention_kernel` on sm75:
//   program (tile, kv_head, request); BLOCK_M rows where row r is
//   token first_tok + r/G and head kv_head*G + r%G.
//   logits = q.k * softmax_scale * LOG2E + rel_sheared * LOG2E   (dist < E)
//   causal, optional sliding window, online softmax in log2, no sink.
//   out[token, head, :] = acc / l        (float32)
//   lse[head, token]    = (m + log2(l)) * ln2   (float32)
//
// Sheared rel table (built by attention.py):
//   E_PAD    = E + 256
//   tile_end = min((tok / 128 + 1) * 128, q_len)
//   rel_base = (past + tile_end + 127) / 128 * 128 - E_PAD
//   addr     = rel + token * stride_rel_t + head * E_PAD - rel_base + key
//
// Build: nvcc -arch=sm_75 -O3 -shared -Xcompiler -fPIC -cudart=static \
//          rel_attn_vllm.cu -o librelattn_sm75.so
#include <cmath>
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_bf16.h>

using namespace nvcuda;

#define NTOK 16
#define BLK_M 48           // NTOK * G, with G = 3
#define BLK_N 64
#define D 128
#define NWARP 3
#define LOG2E_F ((float)M_LOG2E)
#define LN2_F 0.6931471805599453f

__device__ __forceinline__ float e4m3_to_float(unsigned char b) {
    const int s = (b >> 7) & 1, e = (b >> 3) & 0xF, m = b & 0x7;
    float v;
    // E4M3: e == 0 is subnormal (m * 2^-9); e == 15 is NOT inf, it is the top
    // binade (256..448) except for the m == 7 NaN patterns 0x7F / 0xFF.
    if (e == 0) v = (float)m * (1.0f / 512.0f);
    else if (e == 15 && m == 7) v = NAN;
    else v = (1.0f + (float)m / 8.0f) * exp2f((float)e - 7.0f);
    return s ? -v : v;
}

template <bool FP8>
__device__ __forceinline__ void stage_kv(const void* base, __half* dst, int k0, int seqlen,
                                         int PAGE, long s_blk, long s_slot, long s_head, int hk,
                                         const int* bt, int tid, int nthreads, const __half* lut) {
    const int elem = FP8 ? 1 : 2;
    for (int i = tid; i < BLK_N * (D / 8); i += nthreads) {
        const int r = i / (D / 8), c = (i % (D / 8)) * 8;
        const int key = k0 + r;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (key < seqlen) {
            const int page = bt[key / PAGE], slot = key % PAGE;
            const char* src = (const char*)base
                + ((long)page * s_blk + (long)slot * s_slot + (long)hk * s_head) * elem
                + (long)c * elem;   // strides from the tensor: _split_kv_cache is a transposed view
            if (FP8) {
                const uint2 h2 = *reinterpret_cast<const uint2*>(src);
                val = make_uint4(h2.x, h2.y, 0, 0);
            } else {
                val = *reinterpret_cast<const uint4*>(src);
            }
        }
        uint4 outv = val;
        if (FP8) {
            const unsigned char* b = reinterpret_cast<const unsigned char*>(&val);
            unsigned* op = reinterpret_cast<unsigned*>(&outv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2 h = __halves2half2(lut[b[2 * j]], lut[b[2 * j + 1]]);
                op[j] = *reinterpret_cast<unsigned*>(&h);
            }
        }
        *reinterpret_cast<uint4*>(dst + r * D + c) = outv;
    }
}

// extern "C" so the symbol is easy to find in the cubin (driver-API launch).
extern "C" __global__ void __launch_bounds__(96) rel_attn_kernel(
        const __half* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
        const __half* __restrict__ rel, float* __restrict__ out, float* __restrict__ lse,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int* __restrict__ cu_seqlens_q,
        int HQ, int HKV, int G, int E, int WINDOW, int PAGE, int bt_stride,
        long stride_q_t, long stride_q_h, long s_blk, long s_slot, long s_head,
        long stride_rel_t, long stride_rel_h,
        long out_t, long out_h, long lse_h, long lse_t,
        float softmax_scale, int fp8) {
    extern __shared__ __align__(16) unsigned char raw[];
    __half* ks = (__half*)raw;
    __half* vs = ks + BLK_N * D;
    __half* qsm = vs + BLK_N * D;
    float* sc = (float*)(qsm + BLK_M * D);
    __half* ps = (__half*)(sc + NWARP * 256);
    float* mrow = (float*)(ps + NWARP * 256);
    float* lrow = mrow + BLK_M;
    float* arow = lrow + BLK_M;
    __half* lut = (__half*)(arow + BLK_M);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_head = blockIdx.y, req = blockIdx.z;
    block_table += (long)req * bt_stride;   // this request's row of the table
    const int E_PAD = E + 256;

    const int q_start = cu_seqlens_q[req];
    const int q_len = cu_seqlens_q[req + 1] - q_start;
    const int first_tok = blockIdx.x * NTOK;
    if (first_tok >= q_len) return;
    const int seqlen_k = seq_lens[req];
    const int past = seqlen_k - q_len;

    if (fp8)
        for (int i = tid; i < 256; i += blockDim.x) lut[i] = __float2half(e4m3_to_float((unsigned char)i));

    for (int i = tid; i < BLK_M; i += blockDim.x) { mrow[i] = -INFINITY; lrow[i] = 0.f; }

    // stage Q rows
    for (int i = tid; i < BLK_M * (D / 8); i += blockDim.x) {
        const int r = i / (D / 8), c = (i % (D / 8)) * 8;
        const int tok = first_tok + r / G;
        const int head = kv_head * G + r % G;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (tok < q_len)
            val = *reinterpret_cast<const uint4*>(q + (long)(q_start + tok) * stride_q_t
                                                  + (long)head * stride_q_h + c);
        *reinterpret_cast<uint4*>(qsm + r * D + c) = val;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[D / 16];
    #pragma unroll
    for (int kb = 0; kb < D / 16; ++kb)
        wmma::load_matrix_sync(qf[kb], qsm + warp * 16 * D + kb * 16, D);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> of[D / 16];
    #pragma unroll
    for (int i = 0; i < D / 16; ++i) wmma::fill_fragment(of[i], 0.f);

    const int pos_lo = past + first_tok;
    const int pos_hi = past + min(first_tok + NTOK, q_len) - 1;
    int k_begin = 0;
    if (WINDOW > 0) k_begin = max(0, pos_lo - (WINDOW - 1)) / BLK_N * BLK_N;
    const int k_end = min(pos_hi + 1, seqlen_k);
    const int lane_row_lo = lane >> 2;

    for (int k0 = k_begin; k0 < k_end; k0 += BLK_N) {
        __syncthreads();
        if (fp8) {
            stage_kv<true>(kc, ks, k0, seqlen_k, PAGE, s_blk, s_slot, s_head, kv_head,
                           block_table, tid, blockDim.x, lut);
            stage_kv<true>(vc, vs, k0, seqlen_k, PAGE, s_blk, s_slot, s_head, kv_head,
                           block_table, tid, blockDim.x, lut);
        } else {
            stage_kv<false>(kc, ks, k0, seqlen_k, PAGE, s_blk, s_slot, s_head, kv_head,
                            block_table, tid, blockDim.x, lut);
            stage_kv<false>(vc, vs, k0, seqlen_k, PAGE, s_blk, s_slot, s_head, kv_head,
                            block_table, tid, blockDim.x, lut);
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < BLK_N / 16; ++g) {
            const int g0 = k0 + g * 16;
            if (g0 > pos_hi) break;

            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.f);
            #pragma unroll
            for (int kb = 0; kb < D / 16; ++kb) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kf;
                wmma::load_matrix_sync(kf, ks + g * 16 * D + kb * 16, D);
                wmma::mma_sync(sf, qf[kb], kf, sf);
            }
            float* mysc = sc + warp * 256;
            wmma::store_matrix_sync(mysc, sf, 16, wmma::mem_row_major);
            __syncwarp();

            if (lane < 16) {
                const int rr = warp * 16 + lane;               // row in the block
                const int tok = first_tok + rr / G;
                const int head = kv_head * G + rr % G;
                const bool row_on = (rr < BLK_M) && (tok < q_len);
                const int pos = past + tok;
                const int tile_end = min(((tok >> 7) + 1) << 7, q_len);
                const int rel_base = (((past + tile_end + 127) >> 7) << 7) - E_PAD;
                const __half* rel_row = rel + (long)(q_start + tok) * stride_rel_t
                                        + (long)head * stride_rel_h - rel_base;
                const float mn = mrow[rr];
                float s[16], rmax = -INFINITY;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int key = g0 + j;
                    const int dist = pos - key;
                    float x = mysc[lane * 16 + j] * softmax_scale * LOG2E_F;
                    const bool vis = row_on && key < seqlen_k && dist >= 0
                                     && (WINDOW == 0 || dist < WINDOW);
                    if (vis) {
                        if (dist < E) x += __half2float(rel_row[key]) * LOG2E_F;
                    } else {
                        x = -INFINITY;
                    }
                    s[j] = x;
                    rmax = fmaxf(rmax, x);
                }
                const float mnew = fmaxf(mn, rmax);
                // rows with no visible key keep m = -inf; exp2 of (-inf - -inf)
                // is NaN, so the shifted max is clamped for the exponentials
                const float m_safe = (mnew == -INFINITY) ? 0.f : mnew;
                const float alpha = (mn == -INFINITY) ? 0.f : exp2f(mn - mnew);
                float sum = 0.f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float p = exp2f(s[j] - m_safe);
                    sum += p;
                    ps[warp * 256 + lane * 16 + j] = __float2half(p);
                }
                mrow[rr] = mnew;
                lrow[rr] = lrow[rr] * alpha + sum;
                arow[rr] = alpha;
            }
            __syncwarp();

            const float a_lo = arow[warp * 16 + lane_row_lo];
            const float a_hi = arow[warp * 16 + lane_row_lo + 8];
            #pragma unroll
            for (int dt = 0; dt < D / 16; ++dt) {
                of[dt].x[0] *= a_lo; of[dt].x[1] *= a_lo;
                of[dt].x[4] *= a_lo; of[dt].x[5] *= a_lo;
                of[dt].x[2] *= a_hi; of[dt].x[3] *= a_hi;
                of[dt].x[6] *= a_hi; of[dt].x[7] *= a_hi;
            }

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pf;
            wmma::load_matrix_sync(pf, ps + warp * 256, 16);
            #pragma unroll
            for (int dt = 0; dt < D / 16; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
                wmma::load_matrix_sync(vf, vs + g * 16 * D + dt * 16, D);
                wmma::mma_sync(of[dt], pf, vf, of[dt]);
            }
            __syncwarp();
        }
    }

    // write out + lse
    const int rl = lane_row_lo, cl = (lane & 3) * 2;
    #pragma unroll
    for (int half_ = 0; half_ < 2; ++half_) {
        const int rr = warp * 16 + rl + half_ * 8;
        const int tok = first_tok + rr / G;
        const int head = kv_head * G + rr % G;
        const bool row_on = (rr < BLK_M) && (tok < q_len);
        if (!row_on) continue;
        // a row with no visible key has l == 0: emit 0 and lse = -inf, not NaN
        const float l_raw = lrow[rr];
        const bool empty = (l_raw == 0.f);
        const float l = empty ? 1.f : l_raw;
        const long tok_glob = q_start + tok;
        #pragma unroll
        for (int dt = 0; dt < D / 16; ++dt) {
            float* dst = out + tok_glob * out_t + (long)head * out_h + dt * 16 + cl;
            dst[0] = of[dt].x[half_ * 2 + 0] / l;
            dst[1] = of[dt].x[half_ * 2 + 1] / l;
            dst[8] = of[dt].x[half_ * 2 + 4] / l;
            dst[9] = of[dt].x[half_ * 2 + 5] / l;
        }
        if ((lane & 3) == 0)
            lse[(long)head * lse_h + tok_glob * lse_t] = empty
                ? -INFINITY
                : (mrow[rr] + log2f(l_raw)) * LN2_F;
    }
}

// ---------------------------------------------------------------- launcher
// The kernel is launched with cudaLaunchKernel on the CALLER's stream instead of
// the <<<>>> syntax, which targets the legacy default stream. Capturing a legacy
// default stream launch is illegal, which is what produced the illegal-access
// errors during vLLM's CUDA-graph capture.
extern "C" int rel_attn_launch(const void* q, const void* kc, const void* vc, const void* rel,
                               void* out, void* lse, const int* block_table,
                               const int* seq_lens, const int* cu_seqlens_q,
                               int num_reqs, int max_query_len, int HQ, int HKV, int G,
                               int E, int WINDOW, int PAGE, int bt_stride,
        long s_blk, long s_slot, long s_head,
                               long stride_q_t, long stride_q_h,
                               long stride_rel_t, long stride_rel_h,
                               long out_t, long out_h, long lse_h, long lse_t,
                               float softmax_scale, int fp8, void* stream) {
    const size_t dyn = (size_t)BLK_N * D * 2 * 2 + (size_t)BLK_M * D * 2
                       + NWARP * 256 * 4 + NWARP * 256 * 2 + BLK_M * 4 * 3 + 256 * 2;
    const dim3 grid((max_query_len + NTOK - 1) / NTOK, HKV, num_reqs);
    const dim3 block(32 * NWARP);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    // argument pack, matching the kernel signature exactly
    const __half* a_q = (const __half*)q;
    const void* a_kc = kc;
    const void* a_vc = vc;
    const __half* a_rel = (const __half*)rel;
    float* a_out = (float*)out;
    float* a_lse = (float*)lse;
    const int* a_bt = block_table;
    const int* a_seq = seq_lens;
    const int* a_cu = cu_seqlens_q;
    void* args[] = {
        (void*)&a_q, (void*)&a_kc, (void*)&a_vc, (void*)&a_rel, (void*)&a_out, (void*)&a_lse,
        (void*)&a_bt, (void*)&a_seq, (void*)&a_cu,
        (void*)&HQ, (void*)&HKV, (void*)&G, (void*)&E, (void*)&WINDOW, (void*)&PAGE,
        // the order below must match the kernel parameters exactly
        (void*)&bt_stride, (void*)&stride_q_t, (void*)&stride_q_h,
        (void*)&s_blk, (void*)&s_slot, (void*)&s_head,
        (void*)&stride_rel_t, (void*)&stride_rel_h, (void*)&out_t, (void*)&out_h,
        (void*)&lse_h, (void*)&lse_t, (void*)&softmax_scale, (void*)&fp8};

    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(rel_attn_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn + 2048);
        init = true;
    }
    cudaError_t e = cudaLaunchKernel((const void*)rel_attn_kernel, grid, block, args, dyn, s);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaGetLastError();
}

extern "C" const char* rel_attn_errstr(int code) {
    return cudaGetErrorString((cudaError_t)code);
}

// =====================================================================
// Decode path: split-K relative attention with gate + sink.
//
// Same row mapping as the prefill kernel (16 tokens x G heads per block),
// but the key range is sliced across `num_splits` blocks and the result is
// either written as fp32 partials (num_splits > 1, merged by
// rel_attn_combine_kernel) or fused into the gated bf16 output.
// =====================================================================

__device__ __forceinline__ float load_gs(const void* base, long idx, int half_storage) {
    // byte-wise addressing: an fp16 element is 2 bytes, an fp32 one is 4
    const char* p = reinterpret_cast<const char*>(base)
                    + idx * (half_storage ? 2 : 4);
    return half_storage ? __half2float(*reinterpret_cast<const __half*>(p))
                        : *reinterpret_cast<const float*>(p);
}

__device__ __forceinline__ void store_out(void* dst, float v, int bf) {
    if (bf) *reinterpret_cast<__nv_bfloat16*>(dst) = __float2bfloat16(v);
    else *reinterpret_cast<__half*>(dst) = __float2half(v);
}

extern "C" __global__ void __launch_bounds__(96) rel_attn_decode_kernel(
        const __half* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
        const __half* __restrict__ rel,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
        void* __restrict__ out_ptr,   // fp16 or bf16 storage
        const void* __restrict__ gate, const void* __restrict__ sink,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int* __restrict__ cu_seqlens_q,
        int HQ, int HKV, int G, int E, int WINDOW, int PAGE, int bt_stride,
        int num_splits,
        long stride_q_t, long stride_q_h, long s_blk, long s_slot, long s_head,
        long stride_rel_t, long stride_rel_h,
        long p_split, long p_tok, long p_head,
        long ml_split, long ml_tok,
        int gate_stride, int sink_stride,
        float softmax_scale, int fp8, int out_bf, int gs_half) {
    extern __shared__ __align__(16) unsigned char raw[];
    __half* ks = (__half*)raw;
    __half* vs = ks + BLK_N * D;
    __half* qsm = vs + BLK_N * D;
    float* sc = (float*)(qsm + BLK_M * D);
    __half* ps = (__half*)(sc + NWARP * 256);
    float* mrow = (float*)(ps + NWARP * 256);
    float* lrow = mrow + BLK_M;
    float* arow = lrow + BLK_M;
    __half* lut = (__half*)(arow + BLK_M);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_head = blockIdx.y, req = blockIdx.z, split = blockIdx.x;
    block_table += (long)req * bt_stride;
    const int E_PAD = E + 256;

    const int q_start = cu_seqlens_q[req];
    const int q_len = cu_seqlens_q[req + 1] - q_start;
    if (q_len <= 0) return;
    const int seqlen_k = seq_lens[req];
    const int past = seqlen_k - q_len;

    if (fp8)
        for (int i = tid; i < 256; i += blockDim.x)
            lut[i] = __float2half(e4m3_to_float((unsigned char)i));

    for (int i = tid; i < BLK_M; i += blockDim.x) { mrow[i] = -INFINITY; lrow[i] = 0.f; }

    // stage Q rows (all queries of this request, up to NTOK tokens)
    for (int i = tid; i < BLK_M * (D / 8); i += blockDim.x) {
        const int r = i / (D / 8), c = (i % (D / 8)) * 8;
        const int tok = r / G;
        const int head = kv_head * G + r % G;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (tok < q_len)
            val = *reinterpret_cast<const uint4*>(q + (long)(q_start + tok) * stride_q_t
                                                  + (long)head * stride_q_h + c);
        *reinterpret_cast<uint4*>(qsm + r * D + c) = val;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[D / 16];
    #pragma unroll
    for (int kb = 0; kb < D / 16; ++kb)
        wmma::load_matrix_sync(qf[kb], qsm + warp * 16 * D + kb * 16, D);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> of[D / 16];
    #pragma unroll
    for (int i = 0; i < D / 16; ++i) wmma::fill_fragment(of[i], 0.f);

    const int pos_lo = past;
    const int pos_hi = past + min(16, q_len) - 1;
    int k_begin = 0;
    if (WINDOW > 0) k_begin = max(0, pos_lo - (WINDOW - 1)) / BLK_N * BLK_N;
    const int k_end = min(pos_hi + 1, seqlen_k);

    // this split's key slice, rounded to whole tiles
    const int span = max(k_end - k_begin, 0);
    int chunk = (span + num_splits - 1) / num_splits;
    chunk = ((chunk + BLK_N - 1) / BLK_N) * BLK_N;
    const int k0_split = k_begin + split * chunk;
    const int k1_split = min(k0_split + chunk, k_end);

    const int lane_row_lo = lane >> 2;

    for (int k0 = k0_split; k0 < k1_split; k0 += BLK_N) {
        __syncthreads();
        if (fp8) {
            stage_kv<true>(kc, ks, k0, seqlen_k, PAGE, s_blk, s_slot, s_head, kv_head,
                           block_table, tid, blockDim.x, lut);
            stage_kv<true>(vc, vs, k0, seqlen_k, PAGE, s_blk, s_slot, s_head, kv_head,
                           block_table, tid, blockDim.x, lut);
        } else {
            stage_kv<false>(kc, ks, k0, seqlen_k, PAGE, s_blk, s_slot, s_head, kv_head,
                            block_table, tid, blockDim.x, lut);
            stage_kv<false>(vc, vs, k0, seqlen_k, PAGE, s_blk, s_slot, s_head, kv_head,
                            block_table, tid, blockDim.x, lut);
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int g0 = k0 + g * 16;
            if (g0 > pos_hi) break;

            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.f);
            #pragma unroll
            for (int kb = 0; kb < D / 16; ++kb) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kf;
                wmma::load_matrix_sync(kf, ks + g * 16 * D + kb * 16, D);
                wmma::mma_sync(sf, qf[kb], kf, sf);
            }
            float* mysc = sc + warp * 256;
            wmma::store_matrix_sync(mysc, sf, 16, wmma::mem_row_major);
            __syncwarp();

            if (lane < 16) {
                const int rr = warp * 16 + lane;
                const int tok = rr / G;
                const int head = kv_head * G + rr % G;
                const bool on = (rr < BLK_M) && (tok < q_len);
                const int pos = past + tok;

                const int tile_end = min(((tok >> 7) + 1) << 7, q_len);
                const int rb = (((past + tile_end + 127) >> 7) << 7) - E_PAD;

                float s[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int key = g0 + j;
                    const int dist = pos - key;
                    float v = mysc[lane * 16 + j] * softmax_scale * LOG2E_F;
                    const bool vis = on && key < seqlen_k && dist >= 0
                                     && (WINDOW == 0 || dist < WINDOW);
                    if (!vis) v = -INFINITY;
                    else if (E > 0 && dist < E)
                        v += __half2float(rel[(long)(q_start + tok) * stride_rel_t
                                              + (long)head * stride_rel_h
                                              + (long)(key - rb)]) * LOG2E_F;
                    s[j] = v;
                }

                float rmax = -INFINITY;
                #pragma unroll
                for (int j = 0; j < 16; ++j) rmax = fmaxf(rmax, s[j]);
                const float mn = mrow[rr];
                const float mnew = fmaxf(mn, rmax);
                const float m_safe = (mnew == -INFINITY) ? 0.f : mnew;
                const float alpha = (mn == -INFINITY) ? 0.f : exp2f(mn - mnew);

                float sum = 0.f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float p = exp2f(s[j] - m_safe);
                    ps[warp * 256 + lane * 16 + j] = (__half)p;
                    sum += p;
                }
                mrow[rr] = mnew;
                lrow[rr] = lrow[rr] * alpha + sum;
                arow[rr] = alpha;
            }
            __syncwarp();

            const float a_lo = arow[warp * 16 + lane_row_lo];
            const float a_hi = arow[warp * 16 + lane_row_lo + 8];
            #pragma unroll
            for (int dt = 0; dt < D / 16; ++dt) {
                of[dt].x[0] *= a_lo; of[dt].x[1] *= a_lo;
                of[dt].x[4] *= a_lo; of[dt].x[5] *= a_lo;
                of[dt].x[2] *= a_hi; of[dt].x[3] *= a_hi;
                of[dt].x[6] *= a_hi; of[dt].x[7] *= a_hi;
            }

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pf;
            wmma::load_matrix_sync(pf, ps + warp * 256, 16);
            #pragma unroll
            for (int dt = 0; dt < D / 16; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
                wmma::load_matrix_sync(vf, vs + g * 16 * D + dt * 16, D);
                wmma::mma_sync(of[dt], pf, vf, of[dt]);
            }
            __syncwarp();
        }
    }

    // ---- write out
    const int rl = lane_row_lo, cl = (lane & 3) * 2;
    const bool fused = (num_splits == 1);
    const long pspl = (long)split * p_split;

    #pragma unroll
    for (int half_ = 0; half_ < 2; ++half_) {
        const int rr = warp * 16 + rl + half_ * 8;
        const int tok = rr / G;
        const int head = kv_head * G + rr % G;
        if (!((rr < BLK_M) && (tok < q_len))) continue;
        const float l_raw = lrow[rr];
        const bool empty = (l_raw == 0.f);
        const float l = empty ? 1.f : l_raw;
        const long tok_glob = q_start + tok;
        const long base = pspl + tok_glob * p_tok + (long)head * p_head;

        #pragma unroll
        for (int dt = 0; dt < D / 16; ++dt) {
            const int d0 = dt * 16 + cl;
            const float v0 = of[dt].x[half_ * 2 + 0];
            const float v1 = of[dt].x[half_ * 2 + 1];
            const float v8 = of[dt].x[half_ * 2 + 4];
            const float v9 = of[dt].x[half_ * 2 + 5];
            if (!fused) {
                float* dst = part_acc + base + d0;
                dst[0] = v0; dst[1] = v1; dst[8] = v8; dst[9] = v9;
            } else {
                const float lse_ln = empty ? -INFINITY
                                          : (mrow[rr] + log2f(l_raw)) * LN2_F;
                const long gbase = (long)tok_glob * gate_stride + head * D + d0;
                const float sg = 1.f / (1.f + expf(-load_gs(gate, gbase, gs_half)));
                const float sg1 = 1.f / (1.f + expf(-load_gs(gate, gbase + 1, gs_half)));
                const float sg8 = 1.f / (1.f + expf(-load_gs(gate, gbase + 8, gs_half)));
                const float sg9 = 1.f / (1.f + expf(-load_gs(gate, gbase + 9, gs_half)));
                const float sk = 1.f / (1.f + expf(-(lse_ln
                    - load_gs(sink, (long)tok_glob * sink_stride + head, gs_half))));
                char* dst = (char*)out_ptr + (tok_glob * (HQ * D) + (long)head * D + d0) * 2;
                store_out(dst + 0, v0 / l * sg * sk, out_bf);
                store_out(dst + 2, v1 / l * sg1 * sk, out_bf);
                store_out(dst + 16, v8 / l * sg8 * sk, out_bf);
                store_out(dst + 18, v9 / l * sg9 * sk, out_bf);
            }
        }
        if (!fused && ((lane & 3) == 0)) {
            const long mbase = (long)split * ml_split + tok_glob * ml_tok + (long)head;
            part_m[mbase] = mrow[rr];
            part_l[mbase] = l_raw;
        }
    }
}

// Merge the split partials, then apply gate and sink into bf16 output.
extern "C" __global__ void __launch_bounds__(128) rel_attn_combine_kernel(
        const float* __restrict__ part_acc, const float* __restrict__ part_m,
        const float* __restrict__ part_l,
        void* __restrict__ out_ptr,   // fp16 or bf16 storage
        const void* __restrict__ gate, const void* __restrict__ sink,
        int num_tokens, int HQ, int num_splits,
        long p_split, long p_tok, long p_head,
        long ml_split, long ml_tok,
        int gate_stride, int sink_stride, int out_bf, int gs_half) {
    const int tok = blockIdx.x, head = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= D) return;

    float m = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const long mo = (long)s * ml_split + (long)tok * ml_tok + (long)head;
        m = fmaxf(m, part_m[mo]);
    }
    float l = 0.f, acc = 0.f;
    for (int s = 0; s < num_splits; ++s) {
        const long mo = (long)s * ml_split + (long)tok * ml_tok + (long)head;
        const long o = (long)s * p_split + (long)tok * p_tok + (long)head * p_head;
        const float w = (m == -INFINITY) ? 0.f : exp2f(part_m[mo] - m);
        l += part_l[mo] * w;
        acc += part_acc[o + d] * w;
    }
    const bool empty = (l == 0.f);
    const float denom = empty ? 1.f : l;
    const float lse_ln = empty ? -INFINITY : (m + log2f(l)) * LN2_F;
    const float g = 1.f / (1.f + expf(
        -load_gs(gate, (long)tok * gate_stride + head * D + d, gs_half)));
    const float sk = 1.f / (1.f + expf(
        -(lse_ln - load_gs(sink, (long)tok * sink_stride + head, gs_half))));
    store_out((char*)out_ptr + ((long)tok * (HQ * D) + (long)head * D + d) * 2,
              acc / denom * g * sk, out_bf);
}
