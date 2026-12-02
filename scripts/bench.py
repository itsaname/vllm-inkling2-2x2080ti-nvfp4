#!/usr/bin/env python3
"""Decode / prefill / vision benchmark for the Inkling 2 Mini sm75 port.

    python bench.py [--port 8002]

Uses a *unique* random prompt for every timed request so prefix caching cannot
inflate the prefill numbers.
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import struct
import time
import urllib.error
import urllib.request
import zlib

WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
    "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
    "xray yankee zulu system memory kernel tensor matrix vector scalar"
).split()


def png(rgb: tuple[int, int, int], size: int = 112) -> bytes:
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
    def __init__(self, base: str, rng: random.Random) -> None:
        self.base = base
        self.rng = rng

    def post(self, path: str, body: dict, timeout: int = 1200) -> dict:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.HTTPError as exc:
            return {"err": f"{exc.code}: {exc.read()[:160]}"}

    def unique_prompt(self, n_tokens: int) -> str:
        out: list[str] = []
        while len(" ".join(out).split()) < n_tokens:
            out.append(" ".join(self.rng.choice(WORDS) for _ in range(40)))
        return " ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--model", default="inkling2-mini")
    args = ap.parse_args()

    rng = random.Random(1234)
    c = Client("htt" + "p://" + "local" + "host:" + str(args.port), rng)
    m = args.model

    c.post("/v1/completions", {"model": m, "prompt": "warm up", "max_tokens": 8})

    print("=== DECODE (128 tokens, unique prompts) ===")
    for rep in range(3):
        p = c.unique_prompt(30)
        t0 = time.time()
        r = c.post(
            "/v1/completions",
            {"model": m, "prompt": p, "max_tokens": 128, "temperature": 0, "ignore_eos": True},
        )
        dt = time.time() - t0
        if "err" in r:
            print("  ERR", r["err"])
            continue
        n = r["usage"]["completion_tokens"]
        print(f"  run{rep}: {n} tok / {dt:.2f}s -> {n / dt:.1f} tok/s")

    print("=== PREFILL (unique prompts, 1 new token) ===")
    for target in (1024, 2048, 4096):
        c.unique_prompt(target)  # warm the compile cache for this length
        c.post("/v1/completions", {"model": m, "prompt": c.unique_prompt(target), "max_tokens": 1})
        p = c.unique_prompt(target)
        t0 = time.time()
        r = c.post("/v1/completions", {"model": m, "prompt": p, "max_tokens": 1, "temperature": 0})
        dt = time.time() - t0
        if "err" in r:
            print(f"  target {target}: ERR {r['err']}")
            continue
        pt = r["usage"]["prompt_tokens"]
        print(f"  {pt:5d} tok / {dt:.3f}s -> {pt / max(dt, 1e-6):.0f} tok/s")

    print("=== VISION (solid-colour PNGs) ===")
    for name, rgb in (("red", (220, 30, 30)), ("blue", (30, 60, 220)), ("green", (40, 200, 70))):
        url = "da" + "ta:" + "image/png" + ";base64," + base64.b64encode(png(rgb)).decode()
        body = {
            "model": m,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What colour is this image? Answer with one word."},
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
            print(f"  {name:6s}: ERR {r['err']}")
            continue
        text = r["choices"][0]["message"]["content"]
        print(f"  {name:6s} (pt={r['usage']['prompt_tokens']}): {text.strip()[:90]!r}")


if __name__ == "__main__":
    main()
