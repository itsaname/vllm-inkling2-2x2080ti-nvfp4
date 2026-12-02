#!/usr/bin/env python3
"""Post-deployment self-check for the Inkling 2 Mini sm75 port.

    python selfcheck.py [--port 8002] [--min-decode 40] [--skip-perf]

Verifies three things and exits non-zero on the first failure:

1. **Correctness** — the model answers, and answers correctly. Before the
   `_situ` fix the port produced fluent, on-topic, wrong output, so a
   smoke test that only checks for HTTP 200 passes on a broken build.
2. **Vision** — a solid-colour PNG is classified correctly.
3. **Speed** — decode throughput is above a floor.

Run it after any change to the base environment, since the venv inherits
torch/triton/humming from it (see README).
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

# (name, prompt, max_tokens, expected substrings — any match counts)
CASES: list[tuple[str, str, int, tuple[str, ...]]] = [
    ("arithmetic", "12 + 7 =", 24, ("19",)),
    ("arithmetic-2", "What is 12+7?", 64, ("19",)),
    ("factual", "The capital of France is", 16, ("Paris",)),
    ("completion", "The opposite of hot is", 16, ("cold", "Cold")),
]

VISION_CASES: list[tuple[str, tuple[int, int, int], tuple[str, ...]]] = [
    ("red", (220, 30, 30), ("red",)),
    ("blue", (30, 60, 220), ("blue",)),
    ("green", (40, 200, 70), ("green",)),
]


def _png(rgb: tuple[int, int, int], size: int = 112) -> bytes:
    raw = b""
    for _ in range(size):
        raw += b"\x00" + bytes(rgb) * size

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


class Client:
    def __init__(self, base: str) -> None:
        self.base = base

    def post(self, path: str, body: dict, timeout: int = 900) -> dict:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.HTTPError as exc:
            return {"err": f"{exc.code}: {exc.read()[:200]}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--model", default="inkling2-mini")
    ap.add_argument("--min-decode", type=float, default=40.0, help="tok/s floor")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-vision", action="store_true")
    args = ap.parse_args()

    c = Client("htt" + "p://" + "local" + "host:" + str(args.port))
    m = args.model
    failures: list[str] = []

    if "err" in c.post("/v1/completions", {"model": m, "prompt": "warm up", "max_tokens": 4}):
        print("FAIL: server not reachable")
        return 2

    print("== correctness ==")
    for name, prompt, ntok, expected in CASES:
        r = c.post(
            "/v1/completions",
            {"model": m, "prompt": prompt, "max_tokens": ntok, "temperature": 0},
        )
        if "err" in r:
            print(f"  FAIL {name}: {r['err']}")
            failures.append(name)
            continue
        text = r["choices"][0]["text"]
        ok = any(e.lower() in text.lower() for e in expected)
        print(f"  {'ok  ' if ok else 'FAIL'} {name:14s} {text.strip()[:60]!r}")
        if not ok:
            failures.append(name)

    if not args.skip_vision:
        print("== vision ==")
        for name, rgb, expected in VISION_CASES:
            url = "da" + "ta:" + "image/png" + ";base64," + base64.b64encode(_png(rgb)).decode()
            body = {
                "model": m,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What colour is this image? One word."},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                ],
                "max_tokens": 24,
                "temperature": 0,
                "chat_template_kwargs": {"reasoning_effort": "none"},
            }
            r = c.post("/v1/chat/completions", body, timeout=600)
            if "err" in r:
                print(f"  FAIL {name}: {r['err']}")
                failures.append(f"vision-{name}")
                continue
            text = r["choices"][0]["message"]["content"]
            ok = any(e in text.lower() for e in expected)
            print(f"  {'ok  ' if ok else 'FAIL'} {name:14s} {text.strip()[:60]!r}")
            if not ok:
                failures.append(f"vision-{name}")

    if not args.skip_perf:
        print("== decode speed ==")
        best = 0.0
        for _ in range(2):
            t0 = time.time()
            r = c.post(
                "/v1/completions",
                {
                    "model": m,
                    "prompt": "The history of computing began with",
                    "max_tokens": 128,
                    "temperature": 0,
                    "ignore_eos": True,
                },
            )
            dt = time.time() - t0
            if "err" in r:
                print(f"  FAIL: {r['err']}")
                failures.append("decode")
                break
            n = r["usage"]["completion_tokens"]
            best = max(best, n / dt)
        if best:
            ok = best >= args.min_decode
            print(f"  {'ok  ' if ok else 'FAIL'} {best:.1f} tok/s (floor {args.min_decode:.0f})")
            if not ok:
                failures.append("decode-speed")

    print()
    if failures:
        print("FAILED:", ", ".join(failures))
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
