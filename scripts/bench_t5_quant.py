"""Benchmark UMT5-XXL BF16 vs 8-bit vs 4-bit (memory, speed, and cosine parity vs BF16)."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlx_pixrenderer.text_encoder import UMT5Encoder, clean_text


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--t5-dir", required=True)
    p.add_argument("--prompt", default=str(ROOT / "upstream/examples/coast/morning.txt"))
    p.add_argument("--out", default=str(ROOT / "outputs/bench/t5_quant.json"))
    args = p.parse_args()

    t5_dir = Path(args.t5_dir)
    prompt = Path(args.prompt).read_text(encoding="utf-8").strip() if args.prompt.endswith(".txt") else args.prompt
    tok = AutoTokenizer.from_pretrained(str(t5_dir / "tokenizer"))
    batch = tok(
        [clean_text(prompt)],
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=UMT5Encoder.max_tokens,
        add_special_tokens=True,
    )
    ids = mx.array(batch["input_ids"], dtype=mx.int32)
    mask = mx.array(batch["attention_mask"], dtype=mx.int32)
    valid_len = int(batch["attention_mask"].sum())

    ref_np = None
    rows = []
    for label, bits in (("bf16", None), ("q8_g64", 8), ("q4_g64", 4)):
        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        enc = UMT5Encoder()
        enc.load_weights(list(mx.load(str(t5_dir / "t5.safetensors")).items()), strict=True)
        if bits is not None:
            # Quantize transformer block linears only; keep 256k token embedding in bf16 or q8
            nn.quantize(
                enc,
                group_size=64,
                bits=bits,
                class_predicate=lambda path, m: isinstance(m, (nn.Linear, nn.Embedding)) and (
                    isinstance(m, nn.Linear) or bits >= 8
                ),
            )
        mx.eval(enc.parameters())
        load_s = time.perf_counter() - t0
        weights_gib = mx.get_active_memory() / 1024**3

        t1 = time.perf_counter()
        emb = enc(ids, mask)[0, :valid_len]
        mx.eval(emb)
        enc_s = time.perf_counter() - t1
        peak_gib = mx.get_peak_memory() / 1024**3

        arr = np.asarray(emb.astype(mx.float32))
        row = {
            "label": label,
            "bits": bits,
            "valid_tokens": valid_len,
            "weights_gib": round(weights_gib, 2),
            "peak_gib": round(peak_gib, 2),
            "load_s": round(load_s, 2),
            "encode_s": round(enc_s, 2),
            "emb_std": round(float(arr.std()), 4),
            "emb_max_abs": round(float(np.abs(arr).max()), 4),
        }
        if ref_np is None:
            ref_np = arr
            row["cos_vs_bf16"] = 1.0
        else:
            a, b = ref_np.ravel(), arr.ravel()
            row["cos_vs_bf16"] = round(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)), 6)
        print(f"[T5] {row}", flush=True)
        rows.append(row)
        del enc
        gc.collect()
        mx.clear_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
