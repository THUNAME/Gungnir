#!/usr/bin/env python3
"""正式 base16 反馈 + 在线微调异步流水线入口（每 token 4 bit，目标长度 ≤ /64）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Gungnir"))

import async_feedback_frp_pipeline as ap
import feedback_frp_pipeline as fp
import online_finetune_async_pipeline as online
from base16_runtime import Base16ModelGenerator, Base16ModelTrainer
from early_stop_prober import EarlyStopBatchProber


class Base16FeedbackPipeline(online.OnlineFeedbackPipeline):
    def _write_outputs(self, started: float) -> dict:
        summary = super()._write_outputs(started)
        summary["architecture"] = "base16_nibble_feedback_online_v1"
        fp.atomic_write(
            self.output_dir / "summary.json",
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        )
        return summary


def main() -> None:
    args = online.parse_args()
    root = args.gungnir_root.resolve()
    contexts = fp.read_contexts(args.input)
    work_dir = args.output_dir / args.run_id
    work_dir.mkdir(parents=True, exist_ok=False)
    generator = Base16ModelGenerator(
        root=root,
        model_path=args.model_path or ROOT / "model/Gungnir.pth",
        dataset=args.dataset,
        device_name=args.device,
        batch_size=args.generator_batch_size,
        max_length=args.max_length,
        top_p=args.top_p,
        temperature=args.temperature,
        seed=args.seed,
        use_kv_cache=True,
    )
    prober = EarlyStopBatchProber(
        root=root, local_ipv6=args.local_ipv6,
        generated_folder=work_dir / "generated", zmap_folder=work_dir / "zmap",
        interface=args.interface, dns_domain=args.dns_domain,
        batch_rate=args.batch_rate, bgp_rate=args.bgp_rate, as_rate=args.as_rate,
        batch_targets=args.batch_targets, zmap_workers=args.zmap_workers,
        zmap_path=args.zmap_path,
        partial_fullscan_budget_units=(args.partial_fullscan_budget_units if args.partial_refine else 0),
        partial_fullscan_max_suffix_bits=args.partial_fullscan_max_suffix_bits,
    )
    config = ap.AsyncConfig(
        per_bgp_budget=args.per_bgp_budget,
        max_generation_attempts=args.max_generation_attempts,
        candidate_threshold=args.response_threshold,
        correction_threshold=args.response_threshold,
        granularity_correction_enabled=args.granularity_correction,
        generation_group_size=args.generation_group_size,
        max_idle_passes=args.max_idle_passes,
        scan_batch_candidates=args.scan_batch_candidates,
        scan_max_wait=args.scan_max_wait,
        queue_capacity=args.queue_capacity,
        mixed_scan=args.mixed_scan,
        zmap_workers=args.zmap_workers,
        decode_dedup=args.decode_dedup,
        fixed_raw_budget=args.fixed_raw_budget,
        partial_refine_enabled=args.partial_refine,
        partial_refine_min_hits=args.partial_refine_min_hits,
        partial_refine_max_depth=args.partial_refine_max_depth,
        partial_refine_max_children_per_node=args.partial_refine_max_children_per_node,
        partial_refine_budget_units_per_bgp=args.partial_refine_budget_units_per_bgp,
        partial_refine_global_budget_units=args.partial_refine_global_budget_units,
        partial_fullscan_budget_units=(args.partial_fullscan_budget_units if args.partial_refine else 0),
        partial_fullscan_max_suffix_bits=args.partial_fullscan_max_suffix_bits,
    )
    pipeline = Base16FeedbackPipeline(contexts, generator, prober, config, work_dir)
    if args.online_finetune:
        online_config = online.OnlineConfig(
            batch_size=args.online_batch_size,
            learning_rate=args.online_learning_rate,
            steps=args.online_steps,
            gradient_clip=args.online_gradient_clip,
            flush_partial=args.online_flush_partial,
            keep_checkpoints=args.online_keep_checkpoints,
            min_suffix_bits=args.online_min_suffix_bits,
        )
        pipeline.trainer = Base16ModelTrainer(
            generator, online_config, work_dir / "online_finetune",
            event_sink=pipeline._event,
            error_callback=lambda error: pipeline._fail("model-trainer", error),
        )
    summary = pipeline.run()
    print(json.dumps({
        "work_dir": str(work_dir), "complete": summary["complete"],
        "confirmed_frps": summary["confirmed_frps"], "totals": summary["totals"],
        "timing_seconds": summary["timing_seconds"],
        "online_finetune": summary["online_finetune"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
