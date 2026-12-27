#!/usr/bin/env python3
"""base16 模型四协议离线生成冒烟门控（不发送探测包）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Gungnir"))

import feedback_frp_pipeline as fp
from base16_runtime import Base16ModelGenerator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    contexts = fp.read_contexts(args.input)[:args.limit]
    generator = Base16ModelGenerator(
        root=ROOT / "Gungnir", model_path=args.model, dataset=args.dataset,
        device_name=args.device, batch_size=128, max_length=9,
        top_p=args.top_p, temperature=1.0, seed=0, use_kv_cache=True,
    )
    generated = generator.generate(contexts, args.samples)
    unique_counts = []
    over64 = 0
    over128 = 0
    invalid = 0
    empty_contexts = 0
    for context in contexts:
        items = generated.get(context.key, [])
        if not items:
            empty_contexts += 1
        unique = {str(candidate.network) for candidate in items}
        unique_counts.append(len(unique))
        for candidate in items:
            if candidate.network.prefixlen > 64:
                over64 += 1
            if candidate.network.prefixlen > 128:
                over128 += 1
            if not candidate.network.subnet_of(context.bgp):
                invalid += 1
    unique_mean = sum(unique_counts) / max(1, len(unique_counts))
    multiple = sum(count > 1 for count in unique_counts)
    result = {
        "model": str(args.model), "input": str(args.input),
        "limit": len(contexts), "samples_per_bgp": args.samples,
        "top_p": args.top_p,
        "unique_per_bgp_mean": unique_mean,
        "bgp_with_multiple_unique": multiple,
        "empty_contexts": empty_contexts,
        "over_64_candidates": over64,
        "over_128_candidates": over128,
        "invalid_candidates": invalid,
        "ok": unique_mean >= 2.0 and multiple >= len(contexts) // 2 and invalid == 0 and over128 == 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
