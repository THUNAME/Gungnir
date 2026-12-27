#!/usr/bin/env python3
"""在独立原型中为异步反馈流水线加入确认驱动的在线微调。"""
from __future__ import annotations

import argparse
import ipaddress
import json
import math
import os
import queue
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import async_feedback_frp_pipeline as ap
import feedback_frp_pipeline as fp
from early_stop_prober import EarlyStopBatchProber, EarlyStopProbeResult


@dataclass(frozen=True)
class OnlineConfig:
    batch_size: int = 20
    learning_rate: float = 1e-5
    steps: int = 1
    gradient_clip: float = 1.0
    flush_partial: bool = True
    keep_checkpoints: bool = True
    min_suffix_bits: int = 1

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or not 1 <= self.steps <= 3:
            raise ValueError("online batch_size 必须为正数，steps 必须为 1–3")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("online learning_rate 必须为正有限数")
        if not math.isfinite(self.gradient_clip) or self.gradient_clip <= 0:
            raise ValueError("online gradient_clip 必须为正有限数")
        if self.min_suffix_bits < 0:
            raise ValueError("online min_suffix_bits 必须为非负整数")


@dataclass(frozen=True)
class TrainingSample:
    context_key: str
    confirmed: str
    tokens: tuple[int, ...]
    context_length: int
    target_length: int


class OnlineGeneratorMixin:
    """在 generate 调用期间固定模型版本，训练更新只发生在批次边界。"""

    def _init_online(self) -> None:
        self._online_lock = threading.RLock()
        self._online_version = 0
        self._online_usage = Counter()
        self.last_generation_version = 0

    def generate(self, contexts, count_per_context):
        with self._online_lock:
            self.last_generation_version = self._online_version
            self._online_usage[str(self._online_version)] += 1
            return super().generate(contexts, count_per_context)

    def online_generation_summary(self) -> dict:
        with self._online_lock:
            return {
                "last_generation_version": self.last_generation_version,
                "generation_calls_by_version": dict(self._online_usage),
            }


class OnlineModelGenerator(OnlineGeneratorMixin, fp.GungnirModelGenerator):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_online()


class OnlineTrieGenerator(OnlineGeneratorMixin, ap.TrieDedupGenerator):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_online()


class ModelTrainer:
    """严格确认样本的异步小批量微调；基础权重文件只读。"""

    def __init__(
        self, generator, config: OnlineConfig, output_dir: Path,
        event_sink=None, error_callback=None,
    ) -> None:
        self.generator = generator
        self.config = config
        self.output_dir = output_dir
        self.event_sink = event_sink
        self.error_callback = error_callback
        self.torch = generator.torch
        self.model = generator.model
        self.device = generator.device
        self.vocab = generator.vocab
        self.tokenize = generator.tokenize
        self._queue = queue.Queue()
        self._thread = None
        self._accepting = True
        self._stop = threading.Event()
        self._submit_lock = threading.Lock()
        self._seen = set()
        self._submitted = 0
        self._consumed = 0
        self._skipped_short_suffix = 0
        self._skipped_by_suffix_bits: Counter[int] = Counter()
        self._update_round = 0
        self._version = 0
        self._training_seconds = 0.0
        self._updates = []
        self._rollbacks = 0
        self._errors = []
        self._checkpoints = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._events = ap.EventWriter(output_dir / "online_finetune.jsonl")
        self._freeze_parameters()
        self.optimizer = self.torch.optim.Adam(self._trainable_parameters(), lr=config.learning_rate)
        if config.keep_checkpoints:
            self._checkpoint("initial")

    def _emit(self, name: str, **values) -> None:
        self._events.write(name, **values)
        if self.event_sink is not None:
            self.event_sink(f"online_{name}", **values)

    def _freeze_parameters(self) -> None:
        if not hasattr(self.model, "transformer_encoder") or not hasattr(self.model.transformer_encoder, "layers"):
            raise TypeError("在线微调要求模型暴露 transformer_encoder.layers")
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        layers = list(self.model.transformer_encoder.layers)
        if not layers:
            raise ValueError("模型没有可微调的 Transformer 层")
        for layer in layers:
            for parameter in layer.parameters():
                parameter.requires_grad = True

    def _trainable_parameters(self):
        return [
            parameter for parameter in self.model.transformer_encoder.layers.parameters()
            if parameter.requires_grad
        ]

    def build_sample(self, context: fp.BGPContext, network: fp.IPv6Network) -> TrainingSample:
        network = fp.canonical_network(network)
        if not network.subnet_of(context.bgp):
            raise ValueError(f"确认 FRP 不属于 BGP: {network} / {context.bgp}")
        context_tokens = self.tokenize(context.model_row(), self.vocab)
        full_bits = format(int(network.network_address), "0128b")[:network.prefixlen]
        suffix = full_bits[len(context.bgp_bits):]
        suffix_tokens = [int(bit) for bit in suffix]
        tokens = (
            self.vocab["START_TOKEN"], *context_tokens,
            *suffix_tokens, self.vocab["END_TOKEN"],
        )
        return TrainingSample(
            context_key=context.key,
            confirmed=str(network),
            tokens=tuple(tokens),
            context_length=len(context_tokens),
            target_length=len(suffix_tokens) + 1,
        )

    def submit(self, context: fp.BGPContext, network: fp.IPv6Network) -> bool:
        network = fp.canonical_network(network)
        suffix_bits = network.prefixlen - context.bgp.prefixlen
        if suffix_bits < self.config.min_suffix_bits:
            with self._submit_lock:
                if not self._accepting:
                    return False
                self._skipped_short_suffix += 1
                self._skipped_by_suffix_bits[suffix_bits] += 1
            # 零后缀（confirmed == BGP）样本只监督 END，会把模型强化成直接输出 END 而坍缩。
            self._emit(
                "confirmation_skipped", context=context.key, confirmed=str(network),
                suffix_bits=suffix_bits, min_suffix_bits=self.config.min_suffix_bits,
                cumulative_skipped=self._skipped_short_suffix,
            )
            return False
        key = (context.key, str(network))
        with self._submit_lock:
            if not self._accepting:
                return False
            if key in self._seen:
                return False
            self._seen.add(key)
            self._submitted += 1
            submitted = self._submitted
            self._queue.put_nowait((context, network))
        self._emit(
            "confirmation", context=context.key, confirmed=key[1],
            cumulative_confirmations=submitted, queue_size=self._queue.qsize(),
        )
        return True

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("ModelTrainer 已启动")
        self._thread = threading.Thread(target=self._guard, name="model-trainer", daemon=True)
        self._thread.start()

    def _guard(self) -> None:
        try:
            self._loop()
        except Exception as error:
            self._errors.append(repr(error))
            self._emit("error", error=repr(error))
            if self.error_callback is not None:
                self.error_callback(error)

    def _loop(self) -> None:
        pending = []
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            pending.append(item)
            if len(pending) >= self.config.batch_size:
                batch = pending[:self.config.batch_size]
                del pending[:len(batch)]
                self._update(batch)
        if self.config.flush_partial and pending and not self._stop.is_set():
            self._update(pending)

    def close(self, drain: bool = True) -> None:
        with self._submit_lock:
            self._accepting = False
        if not drain:
            self._stop.set()
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join()
            self._thread = None
        self._events.close()

    def _collate(self, samples: list[TrainingSample]):
        torch = self.torch
        sequences = [torch.tensor(sample.tokens, dtype=torch.long) for sample in samples]
        max_length = max(len(sequence) for sequence in sequences)
        padded = torch.full((len(sequences), max_length), self.vocab["PAD_TOKEN"], dtype=torch.long)
        for index, sequence in enumerate(sequences):
            padded[index, max_length - len(sequence):] = sequence
        inputs = padded[:, :-1].to(self.device)
        targets = padded[:, 1:].to(self.device)
        loss_targets = targets.clone()
        for index, sample in enumerate(samples):
            start = max_length - len(sample.tokens) + sample.context_length
            loss_targets[index, :start] = self.vocab["PAD_TOKEN"]
            loss_targets[index, start + sample.target_length:] = self.vocab["PAD_TOKEN"]
        padding_mask = inputs == self.vocab["PAD_TOKEN"]
        return inputs, targets, loss_targets, padding_mask, max_length

    def _forward(self, inputs, padding_mask):
        torch = self.torch
        batch_size, length = inputs.shape
        causal_mask = torch.triu(
            torch.ones((length, length), dtype=torch.bool, device=self.device), diagonal=1
        )
        if bool(padding_mask.any()):
            # 左 padding 的 PAD query 不能只剩被屏蔽的自身 key，否则注意力产生 NaN。
            heads = self.model.num_heads
            causal_mask = causal_mask.unsqueeze(0).repeat(batch_size * heads, 1, 1)
            causal_mask = causal_mask.view(batch_size, heads, length, length).clone()
            causal_mask.masked_fill_(padding_mask[:, None, :, None], False)
            causal_mask = causal_mask.view(batch_size * heads, length, length)
        return self.model(inputs, mask=causal_mask, src_key_padding_mask=padding_mask)

    def _evaluate(self, samples, inputs, targets, loss_targets, padding_mask, max_length):
        torch = self.torch
        with torch.no_grad():
            outputs = self._forward(inputs, padding_mask)
            loss = torch.nn.functional.cross_entropy(
                outputs.reshape(-1, outputs.size(-1)), loss_targets.reshape(-1),
                ignore_index=self.vocab["PAD_TOKEN"],
            )
            log_probs = torch.log_softmax(outputs, dim=-1)
            sequence_log_probs = []
            for index, sample in enumerate(samples):
                start = max_length - len(sample.tokens) + sample.context_length
                positions = list(range(start, start + sample.target_length))
                selected = log_probs[index, positions, :].gather(
                    1, targets[index, positions].unsqueeze(1)
                ).sum()
                sequence_log_probs.append(float(selected))
            return float(loss), sequence_log_probs

    def _update(self, items) -> None:
        started = time.monotonic()
        samples = [self.build_sample(context, network) for context, network in items]
        with self.generator._online_lock:
            inputs, targets, loss_targets, padding_mask, max_length = self._collate(samples)
            self.model.eval()
            loss_before, probabilities_before = self._evaluate(
                samples, inputs, targets, loss_targets, padding_mask, max_length
            )
            self.model.train()
            step_losses = []
            for _ in range(self.config.steps):
                self.optimizer.zero_grad()
                outputs = self._forward(inputs, padding_mask)
                loss = self.torch.nn.functional.cross_entropy(
                    outputs.reshape(-1, outputs.size(-1)), loss_targets.reshape(-1),
                    ignore_index=self.vocab["PAD_TOKEN"],
                )
                loss.backward()
                self.torch.nn.utils.clip_grad_norm_(
                    self._trainable_parameters(), self.config.gradient_clip
                )
                self.optimizer.step()
                step_losses.append(float(loss))
            self.model.eval()
            loss_after, probabilities_after = self._evaluate(
                samples, inputs, targets, loss_targets, padding_mask, max_length
            )
            self._version += 1
            self._update_round += 1
            self.generator._online_version = self._version
            if self.config.keep_checkpoints:
                self._checkpoint("update")
        self._consumed += len(samples)
        elapsed = time.monotonic() - started
        self._training_seconds += elapsed
        per_sample = [
            {
                "context": sample.context_key,
                "confirmed": sample.confirmed,
                "candidate_log_prob_before": before,
                "candidate_log_prob_after": after,
                "candidate_log_prob_delta": after - before,
                "candidate_token_prob_before": math.exp(before / sample.target_length),
                "candidate_token_prob_after": math.exp(after / sample.target_length),
            }
            for sample, before, after in zip(samples, probabilities_before, probabilities_after)
        ]
        record = {
            "round": self._update_round,
            "model_version": self._version,
            "sample_count": len(samples),
            "cumulative_confirmations": self._submitted,
            "cumulative_training_samples": self._consumed,
            "loss_before": loss_before,
            "step_losses": step_losses,
            "loss_after": loss_after,
            "loss_delta": loss_after - loss_before,
            "mean_candidate_log_prob_before": sum(probabilities_before) / len(samples),
            "mean_candidate_log_prob_after": sum(probabilities_after) / len(samples),
            "elapsed_seconds": elapsed,
            "samples": per_sample,
        }
        self._updates.append(record)
        self._emit("update", **record)

    def _checkpoint(self, reason: str, restored_from: int | None = None) -> None:
        path = self.output_dir / f"model_v{self._version:06d}.pt"
        temporary = path.with_suffix(f".tmp-{os.getpid()}-{threading.get_ident()}")
        payload = {
            "model_version": self._version,
            "update_round": self._update_round,
            "reason": reason,
            "restored_from": restored_from,
            "online_config": asdict(self.config),
            "model_state": {
                key: value.detach().cpu() for key, value in self.model.state_dict().items()
            },
            "optimizer_state": self.optimizer.state_dict(),
        }
        self.torch.save(payload, temporary)
        os.replace(temporary, path)
        self._checkpoints.append(str(path))

    def rollback_last(self) -> bool:
        """显式恢复上一版本；命中退化是否触发回滚由实验控制器判定。"""
        if not self.config.keep_checkpoints:
            raise RuntimeError("checkpoint 回滚需要启用 online_keep_checkpoints")
        if self._version == 0:
            return False
        source = self._version - 1
        path = self.output_dir / f"model_v{source:06d}.pt"
        with self.generator._online_lock:
            try:
                payload = self.torch.load(path, map_location="cpu", weights_only=False)
            except TypeError:
                payload = self.torch.load(path, map_location="cpu")
            self.model.load_state_dict(payload["model_state"])
            self.optimizer.load_state_dict(payload["optimizer_state"])
            for state in self.optimizer.state.values():
                for key, value in state.items():
                    if self.torch.is_tensor(value):
                        state[key] = value.to(self.device)
            self.model.to(self.device).eval()
            self._version += 1
            self.generator._online_version = self._version
            self._rollbacks += 1
            if self.config.keep_checkpoints:
                self._checkpoint("rollback", restored_from=source)
        self._emit(
            "rollback", restored_from=source, model_version=self._version,
            update_round=self._update_round,
        )
        return True

    def summary(self) -> dict:
        return {
            "enabled": True,
            "config": asdict(self.config),
            "model_version": self._version,
            "update_rounds": self._update_round,
            "submitted_confirmations": self._submitted,
            "training_samples": self._consumed,
            "untrained_confirmations": self._submitted - self._consumed,
            "skipped_short_suffix_confirmations": self._skipped_short_suffix,
            "skipped_by_suffix_bits": {
                str(bits): count for bits, count in sorted(self._skipped_by_suffix_bits.items())
            },
            "pending_queue": self._queue.qsize(),
            "training_seconds": self._training_seconds,
            "rollbacks": self._rollbacks,
            "updates": self._updates,
            "checkpoints": self._checkpoints,
            "errors": list(self._errors),
            "generator": self.generator.online_generation_summary(),
        }


class OnlineFeedbackPipeline(ap.AsyncFeedbackPipeline):
    def __init__(self, *args, trainer: ModelTrainer | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.trainer = trainer

    def _confirm_frp(self, context, network) -> bool:
        is_new = super()._confirm_frp(context, network)
        if is_new and self.trainer is not None:
            self.trainer.submit(context, network)
        return is_new

    def _finish_candidate(self, state, confirmed) -> None:
        super()._finish_candidate(state, confirmed)

    def _write_outputs(self, started: float) -> dict:
        summary = super()._write_outputs(started)
        if self.trainer is not None:
            online = self.trainer.summary()
            summary["architecture"] = "online_finetune_feedback_v4"
            summary["timing_seconds"]["online_finetuning"] = online["training_seconds"]
        else:
            online = {"enabled": False}
        summary["online_finetune"] = online
        fp.atomic_write(
            self.output_dir / "summary.json",
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        )
        return summary

    def run(self) -> dict:
        if self.trainer is None:
            return super().run()
        started = time.monotonic()
        self._events = ap.EventWriter(self.output_dir / "events.jsonl")
        self.trainer.start()
        workers = [
            threading.Thread(target=self._guard, args=("scanner", self._scanner_loop), name="scanner"),
            threading.Thread(target=self._guard, args=("corrector", self._corrector_loop), name="corrector"),
            threading.Thread(target=self._guard, args=("generator", self._generator_loop), name="generator"),
        ]
        try:
            try:
                for worker in workers:
                    worker.start()
                while not self.progress.complete.wait(0.25):
                    if self._errors:
                        break
            finally:
                self.stop_event.set()
                for worker in workers:
                    worker.join()
                self.trainer.close(drain=not self._errors)
            if self._errors:
                raise RuntimeError(f"在线反馈流水线失败: {self._errors}")
            summary = self._write_outputs(started)
            self._event(
                "run_complete", confirmed_frps=summary["confirmed_frps"],
                totals=summary["totals"], model_version=summary["online_finetune"]["model_version"],
            )
            return summary
        finally:
            self._events.close()
            self._events = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gungnir-root", type=Path, default=Path(__file__).resolve().parent / "Gungnir")
    parser.add_argument("--local-ipv6", required=True)
    parser.add_argument("--interface", default="eth0")
    parser.add_argument("--zmap-path")
    parser.add_argument("--dns-domain", default="example.com")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--generator-batch-size", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.6)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-bgp-budget", type=int, default=50)
    parser.set_defaults(fixed_raw_budget=False)
    parser.add_argument("--fixed-raw-budget", dest="fixed_raw_budget", action="store_true")
    parser.add_argument("--no-fixed-raw-budget", dest="fixed_raw_budget", action="store_false")
    parser.add_argument(
        "--max-generation-attempts", type=int, default=0,
        help="非 fixed-raw 唯一候选配额模式下每 BGP 最大原始生成尝试次数（拒绝重采样上限）；0 表示沿用旧版连续空轮早停",
    )
    parser.add_argument("--max-idle-passes", type=int, default=16)
    parser.add_argument("--generation-group-size", type=int, default=512)
    parser.add_argument("--scan-batch-candidates", type=int, default=10000)
    parser.add_argument("--scan-max-wait", type=float, default=2.0)
    parser.add_argument("--queue-capacity", type=int, default=20000)
    parser.set_defaults(mixed_scan=True, decode_dedup=True, online_finetune=False, kv_cache=False)
    parser.add_argument("--mixed-scan", dest="mixed_scan", action="store_true")
    parser.add_argument("--no-mixed-scan", dest="mixed_scan", action="store_false")
    parser.add_argument("--zmap-workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--decode-dedup", dest="decode_dedup", action="store_true")
    parser.add_argument("--no-decode-dedup", dest="decode_dedup", action="store_false")
    parser.add_argument(
        "--kv-cache", dest="kv_cache", action="store_true",
        help="启用因果增量解码与 KV cache（使用训练时的因果注意力 mask；默认关闭以保持旧行为）",
    )
    parser.add_argument("--no-kv-cache", dest="kv_cache", action="store_false")
    parser.add_argument("--online-finetune", dest="online_finetune", action="store_true")
    parser.add_argument("--no-online-finetune", dest="online_finetune", action="store_false")
    parser.add_argument("--online-batch-size", type=int, default=20)
    parser.add_argument("--online-learning-rate", type=float, default=1e-5)
    parser.add_argument("--online-steps", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--online-gradient-clip", type=float, default=1.0)
    parser.set_defaults(online_flush_partial=True, online_keep_checkpoints=True)
    parser.add_argument("--online-flush-partial", dest="online_flush_partial", action="store_true")
    parser.add_argument("--no-online-flush-partial", dest="online_flush_partial", action="store_false")
    parser.add_argument("--online-keep-checkpoints", dest="online_keep_checkpoints", action="store_true")
    parser.add_argument("--no-online-checkpoints", dest="online_keep_checkpoints", action="store_false")
    parser.add_argument(
        "--online-min-suffix-bits", type=int, default=1,
        help="在线微调仅接收相对 BGP 后缀长度不少于该值的确认样本；默认 1 排除零后缀 confirmed==BGP 样本，避免模型强化为直接输出 END 而坍缩",
    )
    parser.add_argument(
        "--response-threshold", type=float, default=1.0,
        help="统一的全响应判定阈值；16 地址时 0.75 表示至少 12 个响应",
    )
    parser.add_argument(
        "--granularity-correction", dest="granularity_correction", action="store_true", default=True,
        help="启用向上粒度矫正（默认开启）",
    )
    parser.add_argument(
        "--no-granularity-correction", dest="granularity_correction", action="store_false", default=True,
        help="关闭向上粒度矫正：16/16 严格确认后直接按候选前缀确认",
    )
    parser.add_argument(
        "--partial-refine", dest="partial_refine", action="store_true", default=True,
        help="启用 1~15/16 部分响应向下细化反馈（默认开启）",
    )
    parser.add_argument("--no-partial-refine", dest="partial_refine", action="store_false")
    parser.add_argument("--partial-refine-min-hits", type=int, default=1)
    parser.add_argument("--partial-refine-max-depth", type=int, default=4)
    parser.add_argument("--partial-refine-max-children-per-node", type=int, default=2)
    parser.add_argument("--partial-refine-budget-units-per-bgp", type=int, default=8)
    parser.add_argument("--partial-refine-global-budget-units", type=int, default=1024)
    parser.add_argument("--partial-fullscan-budget-units", type=int, default=1024)
    parser.add_argument("--partial-fullscan-max-suffix-bits", type=int, default=8)
    parser.add_argument("--batch-rate", type=int, default=0)
    parser.add_argument("--bgp-rate", type=float, default=10)
    parser.add_argument("--as-rate", type=float, default=0)
    parser.add_argument("--batch-targets", type=int, default=0)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}")
    args = parser.parse_args()
    if not 0 < args.top_p <= 1 or args.temperature <= 0:
        parser.error("--top-p 必须在 (0,1]，--temperature 必须为正数")
    if args.generator_batch_size <= 0 or args.max_length < 2:
        parser.error("生成 batch size 必须为正数，max-length 至少为 2")
    if args.batch_rate < 0 or args.batch_targets < 0:
        parser.error("batch-rate/batch-targets 不能为负数")
    if not math.isfinite(args.bgp_rate) or not math.isfinite(args.as_rate) or args.bgp_rate <= 0 or args.as_rate < 0:
        parser.error("bgp-rate 必须为正数，as-rate 必须为非负数")
    ipaddress.IPv6Address(args.local_ipv6)
    ap.AsyncConfig(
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
        partial_fullscan_budget_units=args.partial_fullscan_budget_units if args.partial_refine else 0,
        partial_fullscan_max_suffix_bits=args.partial_fullscan_max_suffix_bits,
    )
    OnlineConfig(
        batch_size=args.online_batch_size,
        learning_rate=args.online_learning_rate,
        steps=args.online_steps,
        gradient_clip=args.online_gradient_clip,
        flush_partial=args.online_flush_partial,
        keep_checkpoints=args.online_keep_checkpoints,
        min_suffix_bits=args.online_min_suffix_bits,
    )
    return args


def main() -> None:
    args = parse_args()
    root = args.gungnir_root.resolve()
    contexts = fp.read_contexts(args.input)
    work_dir = args.output_dir / args.run_id
    work_dir.mkdir(parents=True, exist_ok=False)
    generator_arguments = dict(
        root=root,
        model_path=args.model_path or root / "model/Gungnir.pth",
        dataset=args.dataset or root / "data/Population_Gungnir_sample.csv",
        device_name=args.device,
        batch_size=args.generator_batch_size,
        max_length=args.max_length,
        top_p=args.top_p,
        temperature=args.temperature,
        seed=args.seed,
        use_kv_cache=args.kv_cache,
    )
    if args.online_finetune:
        generator_class = OnlineTrieGenerator if args.decode_dedup else OnlineModelGenerator
    else:
        generator_class = ap.TrieDedupGenerator if args.decode_dedup else fp.GungnirModelGenerator
    generator = generator_class(**generator_arguments)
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
    pipeline = OnlineFeedbackPipeline(contexts, generator, prober, config, work_dir)
    if args.online_finetune:
        online_config = OnlineConfig(
            batch_size=args.online_batch_size,
            learning_rate=args.online_learning_rate,
            steps=args.online_steps,
            gradient_clip=args.online_gradient_clip,
            flush_partial=args.online_flush_partial,
            keep_checkpoints=args.online_keep_checkpoints,
            min_suffix_bits=args.online_min_suffix_bits,
        )
        pipeline.trainer = ModelTrainer(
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
