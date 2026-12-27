#!/usr/bin/env python3
"""真正重叠生成、扫描与粒度矫正的异步反馈 FRP 流水线原型。

复用 feedback_frp_pipeline 的模型、ZMap、前缀和输入接口，不修改既有链路。
单个扫描调度线程统一初筛与矫正，中央时间窗可并行执行两个 ZMap worker。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import ipaddress
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import feedback_frp_pipeline as fp
from candidate_trace import write_candidate_trace
from early_stop_prober import EarlyStopBatchProber, EarlyStopProbeResult


@dataclass(frozen=True)
class AsyncConfig:
    per_bgp_budget: int = 50
    max_generation_attempts: int = 0
    candidate_threshold: float = 0.75
    correction_threshold: float = 1.0
    generation_group_size: int = 512
    max_idle_passes: int = 16
    scan_batch_candidates: int = 10000
    scan_max_wait: float = 2.0
    queue_capacity: int = 20000
    mixed_scan: bool = True
    zmap_workers: int = 2
    decode_dedup: bool = True
    fixed_raw_budget: bool = False
    partial_refine_enabled: bool = False
    partial_refine_min_hits: int = 1
    partial_refine_max_depth: int = 4
    partial_refine_max_children_per_node: int = 2
    partial_refine_budget_units_per_bgp: int = 8
    partial_refine_global_budget_units: int = 1024
    partial_fullscan_budget_units: int = 1024
    partial_fullscan_max_suffix_bits: int = 8
    # 关闭时：16/16 严格确认后直接按候选前缀确认，不做向上父前缀粒度矫正。
    granularity_correction_enabled: bool = True

    def __post_init__(self) -> None:
        for name in (
            "per_bgp_budget", "generation_group_size", "max_idle_passes",
            "scan_batch_candidates", "queue_capacity",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须为正整数")
        for name in ("candidate_threshold", "correction_threshold"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} 必须在 (0, 1] 内")
        if not math.isfinite(self.scan_max_wait) or self.scan_max_wait < 0:
            raise ValueError("scan_max_wait 必须是非负有限数")
        if self.max_generation_attempts < 0:
            raise ValueError("max_generation_attempts 必须为非负整数")
        if self.zmap_workers not in (1, 2):
            raise ValueError("zmap_workers 只能为 1 或 2")
        if self.partial_refine_min_hits < 1:
            raise ValueError("partial_refine_min_hits 必须 >= 1")
        for name in (
            "partial_refine_max_depth", "partial_refine_max_children_per_node",
            "partial_refine_budget_units_per_bgp", "partial_refine_global_budget_units",
            "partial_fullscan_budget_units", "partial_fullscan_max_suffix_bits",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} 不能为负")
        if self.partial_refine_max_depth < 1 and self.partial_refine_enabled:
            raise ValueError("partial_refine_max_depth 必须 >= 1")


@dataclass(frozen=True)
class ScanJob:
    candidate: fp.Candidate
    kind: str
    threshold: float
    created_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class ScanOutcome:
    job: ScanJob
    result: fp.ProbeResult | None
    late_suppressed: bool = False


@dataclass
class CorrectionState:
    original: fp.Candidate
    stage: str = "strict"
    best_len: int | None = None
    lc: int = 0
    current_len: int | None = None
    outcomes: dict[int, bool] = field(default_factory=dict)


@dataclass
class PartialRefineState:
    original: fp.Candidate
    hit_indices: tuple[int, ...] = ()
    active_nodes: int = 0
    budget_exhausted: bool = False
    confirmed_children: int = 0


class SharedStats:
    def __init__(self) -> None:
        self._values: Counter[str] = Counter()
        self._lock = threading.Lock()

    def add(self, name: str, value: float = 1) -> None:
        with self._lock:
            self._values[name] += value

    def maximum(self, name: str, value: int) -> None:
        with self._lock:
            self._values[name] = max(self._values[name], value)

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return dict(self._values)


class Progress:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._accepted = 0
        self._terminal = 0
        self._generation_done = False
        self.complete = threading.Event()

    def accept(self) -> None:
        with self._lock:
            self._accepted += 1

    def finish_candidate(self) -> None:
        with self._lock:
            self._terminal += 1
            if self._terminal > self._accepted:
                raise RuntimeError("终态候选数超过已接收候选数")
            self._check_locked()

    def finish_generation(self) -> None:
        with self._lock:
            self._generation_done = True
            self._check_locked()

    def _check_locked(self) -> None:
        if self._generation_done and self._terminal == self._accepted:
            self.complete.set()

    @property
    def generation_done(self) -> bool:
        with self._lock:
            return self._generation_done

    def snapshot(self) -> dict[str, int | bool]:
        with self._lock:
            return {
                "accepted_candidates": self._accepted,
                "terminal_candidates": self._terminal,
                "generation_done": self._generation_done,
            }


class ThreadSafeFeedback:
    """确认索引的读写锁；非 FRP 仍只记录当前候选。"""

    def __init__(self) -> None:
        self.backend = fp.FeedbackIndex()
        self.lock = threading.RLock()

    def add(self, context: fp.BGPContext, network: fp.IPv6Network) -> bool:
        with self.lock:
            return self.backend.add(context, network)

    def contains(self, context: fp.BGPContext, network: fp.IPv6Network) -> bool:
        with self.lock:
            return self.backend.contains(context, network)

    def record_negative(self, candidate: fp.Candidate, hits: int, total: int, reason: str) -> None:
        with self.lock:
            self.backend.record_negative(candidate, hits, total, reason)

    def networks(self, context: fp.BGPContext) -> set[fp.IPv6Network]:
        with self.lock:
            return self.backend.networks(context)

    def remaining_space(self, contexts):
        with self.lock:
            return self.backend.remaining_space(contexts)


@dataclass(frozen=True)
class BatchWorkItem:
    index: int
    candidate: fp.Candidate
    addresses: tuple[str, ...]
    bgp: str
    asn: int


@dataclass
class PreparedScanBatch:
    probe: object
    items: list[BatchWorkItem]


class AdaptiveBatchProber:
    """每候选的地址同窗发送；worker 只执行中央已扣减配额的批次。"""

    def __init__(
        self, root: Path, local_ipv6: str, generated_folder: Path, zmap_folder: Path,
        interface: str, dns_domain: str, batch_rate: int, bgp_rate: float,
        as_rate: float, batch_targets: int, zmap_workers: int = 2,
        zmap_path: str | None = None, pipeline_hook=None,
        consumer_factory=None, parallel_min_candidates: int = 1024,
    ) -> None:
        if zmap_workers not in (1, 2):
            raise ValueError("zmap_workers 只能为 1 或 2")
        root = root.resolve()
        sys.path.insert(0, str(root))
        import adaptive_probe as adaptive

        self.adaptive = adaptive
        self.zmap_workers = zmap_workers
        self.batch_rate = batch_rate
        self.bgp_rate = bgp_rate
        self.as_rate = as_rate
        self.batch_targets = batch_targets
        self.parallel_min_candidates = parallel_min_candidates
        self.consumer_factory = consumer_factory
        self.last_summary = {}
        self._next_window_start = 0.0
        self._next_batch_id = 0
        self._consumers = {}
        resolved_zmap = (
            zmap_path or os.environ.get("GUNGNIR_ZMAP_PATH") or shutil.which("zmap")
        )
        if not resolved_zmap or not os.path.isfile(resolved_zmap) or not os.access(resolved_zmap, os.X_OK):
            raise RuntimeError("找不到可执行 ZMap；请设置 GUNGNIR_ZMAP_PATH 或 --zmap-path")
        self.config = {
            "zmap_path": str(resolved_zmap),
            "generated_folder_path": str(generated_folder),
            "zmap_folder_path": str(zmap_folder),
            "local_ipv6": local_ipv6,
            "interface": interface,
            "dns_domain": dns_domain,
        }
        self.producer = adaptive.AddressProducer(generated_folder, zmap_folder)
        self.window_seconds = (
            batch_targets / batch_rate if batch_rate > 0 and batch_targets > 0 else 20.0
        )
        self.window_seconds = max(
            self.window_seconds,
            1.0 / bgp_rate if bgp_rate > 0 else 0.0,
            1.0 / as_rate if as_rate > 0 else 0.0,
        )
        if pipeline_hook is not None:
            pipeline_hook(self)
        self.global_quota = int(batch_rate * self.window_seconds) if batch_rate > 0 else 0
        self.bgp_quota = max(1, int(bgp_rate * self.window_seconds)) if bgp_rate > 0 else 0
        self.as_quota = max(1, int(as_rate * self.window_seconds)) if as_rate > 0 else 0

    def _consumer(self, protocol: str, port: int, worker_id: int):
        key = (protocol, port, worker_id)
        if key not in self._consumers:
            if self.consumer_factory is not None:
                self._consumers[key] = self.consumer_factory(protocol, port, worker_id)
            else:
                config = dict(self.config)
                config.update(protocol=protocol, port=port)
                self._consumers[key] = self.adaptive.ZMapConsumer(
                    config, self.batch_rate or 1, worker_id
                )
        return self._consumers[key]

    def _worker_count(self, pending: list[BatchWorkItem]) -> int:
        if (
            self.zmap_workers == 1
            or len(pending) < self.parallel_min_candidates
            or len({item.bgp for item in pending}) < 2
        ):
            return 1
        return 2

    def _prepare_window(
        self, pending: list[BatchWorkItem], protocol: str, port: int
    ) -> tuple[list[PreparedScanBatch], list[BatchWorkItem]]:
        workers = self._worker_count(pending)
        job_limit = math.ceil(len(pending) / workers)
        worker_bgp_quota = math.ceil(self.bgp_quota / workers) if self.bgp_quota else 0
        worker_as_quota = math.ceil(self.as_quota / workers) if self.as_quota else 0
        worker_global_quota = math.ceil(self.global_quota / workers) if self.global_quota else 0
        shared_bgp = {}
        shared_as = {}
        shared_global = 0
        assigned = set()
        prepared = []
        for worker_id in range(workers):
            selected = []
            used_targets = 0
            used_bgp = {}
            used_as = {}
            for index, item in enumerate(pending):
                if index in assigned:
                    continue
                if len(selected) >= job_limit:
                    break
                amount = len(item.addresses)
                if self.batch_targets and used_targets + amount > self.batch_targets:
                    continue
                if self.global_quota and (
                    used_targets + amount > worker_global_quota
                    or shared_global + used_targets + amount > self.global_quota
                ):
                    continue
                if self.bgp_quota and (
                    used_bgp.get(item.bgp, 0) + amount > worker_bgp_quota
                    or shared_bgp.get(item.bgp, 0) + used_bgp.get(item.bgp, 0) + amount > self.bgp_quota
                ):
                    continue
                if self.as_quota and (
                    used_as.get(item.asn, 0) + amount > worker_as_quota
                    or shared_as.get(item.asn, 0) + used_as.get(item.asn, 0) + amount > self.as_quota
                ):
                    continue
                selected.append(item)
                assigned.add(index)
                used_targets += amount
                used_bgp[item.bgp] = used_bgp.get(item.bgp, 0) + amount
                used_as[item.asn] = used_as.get(item.asn, 0) + amount
            shared_global += used_targets
            for key, value in used_bgp.items():
                shared_bgp[key] = shared_bgp.get(key, 0) + value
            for key, value in used_as.items():
                shared_as[key] = shared_as.get(key, 0) + value
            if not selected:
                continue
            targets = [
                self.adaptive.Target(
                    address=address, root=str(item.index), bgp_key=item.bgp, as_key=str(item.asn)
                )
                for item in selected for address in item.addresses
            ]
            rate = max(1, int(len(targets) / self.window_seconds))
            if self.batch_rate > 0:
                rate = min(rate, max(1, math.ceil(self.batch_rate / workers)))
            probe = self.producer.produce_targets(
                targets=targets,
                batch_id=self._next_batch_id,
                worker_id=worker_id,
                rate_pps=rate,
                window_seconds=self.window_seconds,
            )
            prepared.append(PreparedScanBatch(probe=probe, items=selected))
            self._next_batch_id += 1
        remaining = [item for index, item in enumerate(pending) if index not in assigned]
        if pending and not prepared:
            raise RuntimeError("当前窗口配额无法容纳任一完整候选，请检查 batch/bgp/as 配额")
        return prepared, remaining

    def probe_batch(self, candidates, threshold: float) -> list[fp.ProbeResult]:
        candidates = list(candidates)
        if not candidates:
            return []
        items = []
        for index, candidate in enumerate(candidates):
            addresses = tuple(self.adaptive._generate_addresses(str(candidate.network)))
            if not addresses:
                raise RuntimeError(f"候选未生成任何探测地址: {candidate.key}")
            items.append(BatchWorkItem(
                index=index,
                candidate=candidate,
                addresses=addresses,
                bgp=str(candidate.context.bgp),
                asn=candidate.context.asnum,
            ))
        results = [None for _ in items]
        summary = Counter()
        groups = {}
        for item in items:
            groups.setdefault(fp.scan_type(item.candidate.context.active_type), []).append(item)
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.zmap_workers) as executor:
            for (protocol, port), group in groups.items():
                pending = list(group)
                summary["protocols"] += 1
                while pending:
                    prepared, remaining = self._prepare_window(pending, protocol, port)
                    # 文件生成完成后再等待窗口，准备耗时不侵蚀实际发送间隔。
                    delay = self._next_window_start - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    submitted_at = time.monotonic()
                    futures = []
                    for batch in prepared:
                        batch.probe.submitted_at = submitted_at
                        consumer = self._consumer(protocol, port, batch.probe.worker_id)
                        futures.append((executor.submit(consumer.scan, batch.probe), batch))
                    self._next_window_start = submitted_at + self.window_seconds
                    summary["windows"] += 1
                    summary["batches"] += len(prepared)
                    for future, batch in futures:
                        active = future.result()
                        summary["probes"] += batch.probe.address_count
                        summary[f"worker_{batch.probe.worker_id}_batches"] += 1
                        for item in batch.items:
                            hits = sum(address in active for address in item.addresses)
                            total = len(item.addresses)
                            required = max(1, math.ceil(total * threshold))
                            results[item.index] = fp.ProbeResult(
                                item.candidate, hits, total, threshold, hits >= required
                            )
                    pending = remaining
        if any(result is None for result in results):
            raise RuntimeError("批量扫描结果不完整")
        self.last_summary = {
            **dict(summary),
            "workers": self.zmap_workers,
            "window_seconds": self.window_seconds,
        }
        return results


@dataclass
class CandidateTrieNode:
    terminal: bool = False
    children: list[CandidateTrieNode | None] = field(default_factory=lambda: [None, None])


class TrieDedupGenerator(fp.GungnirModelGenerator):
    """完整候选路径约束解码；只屏蔽重复 END，不屏蔽整个前缀子树。"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._tries: dict[str, CandidateTrieNode] = {}
        self._empty_node = CandidateTrieNode()
        self._decode_stats: Counter[str] = Counter()

    def _suffix(self, context: fp.BGPContext, network: fp.IPv6Network) -> str:
        if not network.subnet_of(context.bgp):
            raise ValueError("候选不属于对应 BGP")
        bits = format(int(network.network_address), "0128b")[:network.prefixlen]
        return bits[len(context.bgp_bits):]

    def record_candidate(self, candidate: fp.Candidate) -> None:
        node = self._tries.setdefault(candidate.context.key, CandidateTrieNode())
        for bit in self._suffix(candidate.context, candidate.network):
            index = int(bit)
            child = node.children[index]
            if child is None:
                child = CandidateTrieNode()
                node.children[index] = child
            node = child
        node.terminal = True

    def _contains(self, context: fp.BGPContext, network: fp.IPv6Network) -> bool:
        node = self._tries.get(context.key)
        if node is None:
            return False
        for bit in self._suffix(context, network):
            node = node.children[int(bit)]
            if node is None:
                return False
        return node.terminal

    def pop_decode_stats(self) -> dict[str, int]:
        values = dict(self._decode_stats)
        self._decode_stats.clear()
        return values

    def generate(self, contexts, count_per_context):
        # 当前异步调度每次每上下文只生成一个；其他调用保留原后端语义。
        if count_per_context != 1:
            return super().generate(contexts, count_per_context)
        torch = self.torch
        output = {context.key: [] for context in contexts}
        from torch.nn.utils.rnn import pad_sequence

        for offset in range(0, len(contexts), self.batch_size):
            owners = contexts[offset:offset + self.batch_size]
            rows = [self.tokenize(context.model_row(), self.vocab) for context in owners]
            sequences = [
                torch.cat([torch.tensor([2], dtype=torch.long), torch.tensor(row, dtype=torch.long)])
                for row in rows
            ]
            reversed_sequences = [sequence.flip(0) for sequence in sequences]
            padded = pad_sequence(reversed_sequences, batch_first=True, padding_value=5).flip(1)
            batch = padded.to(self.device)
            initial_width = batch.size(1)
            padding_mask = batch == 5
            log_priors = torch.zeros(len(owners), device=self.device)
            finished = torch.zeros(len(owners), dtype=torch.bool, device=self.device)
            # GPU 张量不参与逐行 Python 判断，避免每 token 产生大量同步。
            finished_flags = [False for _ in owners]
            discarded = [False for _ in owners]
            nodes = [
                self._tries.setdefault(context.key, CandidateTrieNode())
                for context in owners
            ]
            depths = [0 for _ in owners]
            use_kv_cache = getattr(self, "use_kv_cache", False)
            kv_cache = None
            prefill_logits = None
            previous_tokens = None
            with torch.no_grad():
                if use_kv_cache:
                    from kv_incremental import prefill_causal, incremental_step
                    prefill_logits, kv_cache = prefill_causal(
                        self.model, batch, padding_mask, self.max_length - 1
                    )
                for step in range(self.max_length - 1):
                    if use_kv_cache:
                        if step == 0:
                            logits = prefill_logits
                        else:
                            logits = incremental_step(
                                self.model, kv_cache, previous_tokens,
                                initial_width + step - 1,
                            )
                    else:
                        logits = self.model(batch, src_key_padding_mask=padding_mask)[:, -1, :]
                    mask_pairs = []
                    duplicate_mask_pairs = []
                    last_step = step == self.max_length - 2
                    for index, (context, node) in enumerate(zip(owners, nodes)):
                        if finished_flags[index]:
                            continue
                        forbidden = set()
                        duplicate_tokens = set()
                        current_length = context.bgp.prefixlen + depths[index]
                        if current_length >= 128:
                            if node.terminal:
                                discarded[index] = True
                                finished[index] = True
                                finished_flags[index] = True
                                self._decode_stats["decode_exhausted"] += 1
                                continue
                            forbidden.update((0, 1))
                        elif node.terminal:
                            forbidden.add(self.vocab["END_TOKEN"])
                            duplicate_tokens.add(self.vocab["END_TOKEN"])
                        if last_step:
                            # 最后一个 bit 后没有再次屏蔽 END 的机会，直接屏蔽重复末位路径。
                            for bit in (0, 1):
                                child = node.children[bit]
                                if child is not None and child.terminal and bit not in forbidden:
                                    forbidden.add(bit)
                                    duplicate_tokens.add(bit)
                        if {0, 1, self.vocab["END_TOKEN"]}.issubset(forbidden):
                            discarded[index] = True
                            finished[index] = True
                            finished_flags[index] = True
                            self._decode_stats["decode_exhausted"] += 1
                            continue
                        mask_pairs.extend((index, token) for token in forbidden)
                        duplicate_mask_pairs.extend((index, token) for token in duplicate_tokens)
                    if mask_pairs:
                        logits[
                            [index for index, _ in mask_pairs],
                            [token for _, token in mask_pairs],
                        ] = float("-inf")
                        self._decode_stats["decode_duplicate_end_masked"] += sum(
                            token == self.vocab["END_TOKEN"] for _, token in duplicate_mask_pairs
                        )
                        self._decode_stats["decode_duplicate_last_bit_masked"] += sum(
                            token in (0, 1) for _, token in duplicate_mask_pairs
                        )
                    was_finished = finished.clone()
                    next_tokens, selected_log_probs = self._sample(logits)
                    next_tokens = torch.where(
                        was_finished.unsqueeze(1),
                        torch.full_like(next_tokens, self.vocab["END_TOKEN"]),
                        next_tokens,
                    )
                    log_priors += selected_log_probs * (~was_finished).float()
                    token_values = next_tokens.squeeze(1).detach().cpu().tolist()
                    for index, token in enumerate(token_values):
                        if finished_flags[index]:
                            continue
                        if token in (0, 1):
                            child = nodes[index].children[token]
                            nodes[index] = child if child is not None else self._empty_node
                            depths[index] += 1
                        if token == self.vocab["END_TOKEN"]:
                            finished_flags[index] = True
                    finished |= next_tokens.squeeze(1) == self.vocab["END_TOKEN"]
                    if use_kv_cache:
                        previous_tokens = next_tokens.squeeze(1)
                    batch = torch.cat([batch, next_tokens], dim=1)
                    padding_mask = torch.cat([
                        padding_mask,
                        torch.zeros((len(owners), 1), dtype=torch.bool, device=self.device),
                    ], dim=1)
                    if bool(finished.all()):
                        break
            for index, context in enumerate(owners):
                if discarded[index]:
                    continue
                generated_tokens = batch[index, initial_width:].detach().cpu().tolist()
                candidate = self._decode(
                    generated_tokens, context, float(log_priors[index])
                )
                if candidate is None:
                    continue
                if self._contains(context, candidate.network):
                    self._decode_stats["decode_duplicate_rejected"] += 1
                    continue
                output[context.key].append(candidate)
        return output


class EventWriter:
    def __init__(self, path: Path) -> None:
        self._output = path.open("w", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, event: str, **values) -> None:
        record = {
            "event": event,
            "monotonic": time.monotonic(),
            **values,
        }
        with self._lock:
            self._output.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._output.flush()

    def close(self) -> None:
        with self._lock:
            self._output.close()


class AsyncFeedbackPipeline:
    """三线程流水线；信号量限制在途候选，内部结果传递无循环等待。"""

    def __init__(
        self, contexts, generator, prober, config: AsyncConfig, output_dir: Path
    ) -> None:
        self.contexts = list(contexts)
        self.generator = generator
        self.prober = prober
        self.config = config
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.states = {context.key: fp.ContextState(context) for context in self.contexts}
        self.feedback = ThreadSafeFeedback()
        self.stats = SharedStats()
        self.progress = Progress()
        # 矫正结果回传不能阻塞 Scanner，否则会和 Corrector 提交任务形成循环等待。
        # 在途原候选由信号量严格限制，因此内部队列的对象数仍受在途状态数约束。
        self.jobs: queue.Queue[ScanJob] = queue.Queue()
        self.observations: queue.Queue[ScanOutcome] = queue.Queue()
        self._screen_slots = threading.BoundedSemaphore(config.queue_capacity)
        self.stop_event = threading.Event()
        self._errors = []
        self._error_lock = threading.Lock()
        self._events: EventWriter | None = None
        # 以下矫正/细化状态只由 Corrector 线程访问。
        self._corrections: dict[tuple[str, str], CorrectionState] = {}
        self._inflight: dict[tuple[str, str], list[tuple[str, str]]] = {}
        self._strict_observations: dict[tuple[str, str], bool] = {}
        self._partial_states: dict[tuple[str, str], PartialRefineState] = {}
        self._partial_inflight: dict[tuple[str, str], list[tuple[tuple[str, str], int]]] = {}
        self._partial_global_units_spent = 0
        self._partial_bgp_units_spent: Counter[str] = Counter()

    def _event(self, name: str, **values) -> None:
        if self._events is not None:
            self._events.write(name, **values)

    def _fail(self, thread_name: str, error: Exception) -> None:
        with self._error_lock:
            self._errors.append({
                "thread": thread_name,
                "error": repr(error),
                "traceback": traceback.format_exc(),
            })
        self._event("worker_error", thread=thread_name, error=repr(error))
        self.stop_event.set()
        self.progress.complete.set()

    def _guard(self, name: str, function) -> None:
        try:
            function()
        except Exception as error:
            self._fail(name, error)

    def _put(self, target: queue.Queue, value) -> bool:
        while not self.stop_event.is_set():
            try:
                target.put(value, timeout=0.1)
                if target is self.jobs:
                    self.stats.maximum("job_queue_high_water", target.qsize())
                else:
                    self.stats.maximum("observation_queue_high_water", target.qsize())
                return True
            except queue.Full:
                continue
        return False

    def _submit(self, candidate: fp.Candidate, kind: str, threshold: float) -> bool:
        return self._put(self.jobs, ScanJob(candidate, kind, threshold))

    def _acquire_screen_slot(self) -> bool:
        while not self.stop_event.is_set():
            if self._screen_slots.acquire(timeout=0.1):
                return True
        return False

    def _candidate_terminal(self) -> None:
        self.progress.finish_candidate()
        self._screen_slots.release()

    def _generator_loop(self) -> None:
        active = list(self.states.values())
        pass_number = 0
        attempt_based_counting = self.config.fixed_raw_budget or self.config.max_generation_attempts > 0
        try:
            while active and not self.stop_event.is_set():
                pass_number += 1
                started = time.monotonic()
                before = {state.context.key: state.generated for state in active}
                raw_count = accepted_count = pass_attempts = 0
                for offset in range(0, len(active), self.config.generation_group_size):
                    chunk = active[offset:offset + self.config.generation_group_size]
                    attempt_states = [state for state in chunk if state.done_reason is None]
                    group = [state.context for state in attempt_states]
                    if not group or self.stop_event.is_set():
                        continue
                    generation_started = time.monotonic()
                    generated = self.generator.generate(group, 1)
                    self.stats.add("generation_seconds", time.monotonic() - generation_started)
                    attempt_count = len(group)
                    for state in attempt_states:
                        state.generation_attempts += 1
                    self.stats.add("generation_attempts", attempt_count)
                    pass_attempts += attempt_count
                    if attempt_based_counting:
                        # 按每次原始生成尝试计数：唯一候选配额模式下用于约束拒绝重采样上限。
                        raw_count += attempt_count
                    pop_decode_stats = getattr(self.generator, "pop_decode_stats", None)
                    if pop_decode_stats is not None:
                        for name, value in pop_decode_stats().items():
                            self.stats.add(name, value)
                    for state in chunk:
                        context = state.context
                        raw = generated.get(context.key, [])
                        if attempt_based_counting:
                            if not raw:
                                self.stats.add("empty_decode")
                        else:
                            raw_count += len(raw)
                        for candidate in raw:
                            if candidate.context.key != context.key or not candidate.network.subnet_of(context.bgp):
                                self.stats.add("invalid_candidates")
                                continue
                            if self.feedback.contains(context, candidate.network):
                                self.stats.add("suppression_hits")
                                continue
                            key = str(candidate.network)
                            if key in state.attempted:
                                self.stats.add("duplicate_candidates")
                                continue
                            if not self._acquire_screen_slot():
                                break
                            state.attempted.add(key)
                            state.candidate_order.append(key)
                            state.generated += 1
                            record_candidate = getattr(self.generator, "record_candidate", None)
                            if record_candidate is not None:
                                record_candidate(candidate)
                            self.progress.accept()
                            self.stats.add("generated")
                            if self._submit(candidate, "screen", self.config.candidate_threshold):
                                accepted_count += 1
                        if self.config.fixed_raw_budget:
                            if state.generation_attempts >= self.config.per_bgp_budget:
                                state.done_reason = "generation_budget_exhausted"
                        elif state.generated >= self.config.per_bgp_budget:
                            state.done_reason = "candidate_budget_exhausted"
                        elif (
                            self.config.max_generation_attempts > 0
                            and state.generation_attempts >= self.config.max_generation_attempts
                        ):
                            state.done_reason = "generation_attempts_exhausted"
                        if self.feedback.contains(context, context.bgp):
                            state.done_reason = "confirmed_space_covered"
                        if self.stop_event.is_set():
                            break
                next_active = []
                for state in active:
                    if state.done_reason is not None:
                        continue
                    if self.config.fixed_raw_budget or self.config.max_generation_attempts > 0:
                        next_active.append(state)
                        continue
                    if state.generated > before[state.context.key]:
                        state.idle_rounds = 0
                    else:
                        state.idle_rounds += 1
                    if state.idle_rounds >= self.config.max_idle_passes:
                        state.done_reason = "generation_exhausted"
                    else:
                        next_active.append(state)
                active = next_active
                self.stats.add("raw_generated", raw_count)
                self.stats.add("generation_passes")
                self._event(
                    "generation_pass", pass_number=pass_number, active_bgp=len(active),
                    raw_generated=raw_count, accepted=accepted_count,
                    generation_attempts=pass_attempts,
                    elapsed_seconds=time.monotonic() - started,
                )
        finally:
            self.progress.finish_generation()
            self._event("generation_finished", passes=pass_number)

    def _ready_kind(self, pending: dict[str, list[ScanJob]]) -> str | None:
        ready = []
        now = time.monotonic()
        for kind, jobs in pending.items():
            if not jobs:
                continue
            if (
                len(jobs) >= self.config.scan_batch_candidates
                or now - jobs[0].created_at >= self.config.scan_max_wait
            ):
                ready.append(kind)
        return min(ready, key=lambda kind: pending[kind][0].created_at) if ready else None

    def _scanner_loop(self) -> None:
        pending: dict[str, list[ScanJob]] = (
            {"mixed": []} if self.config.mixed_scan
            else {"screen": [], "correction": [], "partial": []}
        )

        def append(job: ScanJob) -> None:
            key = "mixed" if self.config.mixed_scan else job.kind
            pending[key].append(job)

        while not self.stop_event.is_set():
            try:
                append(self.jobs.get(timeout=0.05))
            except queue.Empty:
                pass
            for _ in range(self.config.scan_batch_candidates * 2 - 1):
                try:
                    append(self.jobs.get_nowait())
                except queue.Empty:
                    break
            kind = self._ready_kind(pending)
            if kind is None:
                continue
            batch = pending[kind][:self.config.scan_batch_candidates]
            del pending[kind][:len(batch)]
            self._scan_batch(kind, batch)

    def _scan_batch(self, kind: str, batch: list[ScanJob]) -> None:
        scannable = []
        for job in batch:
            if job.kind == "screen" and self.feedback.contains(job.candidate.context, job.candidate.network):
                self.stats.add("late_suppression_hits")
                if not self._put(self.observations, ScanOutcome(job, None, True)):
                    return
            else:
                scannable.append(job)
        if not scannable:
            return
        started = time.monotonic()
        # 扫描只获取完整 hits/total；不同任务的业务阈值在返回后分别重算。
        force_roots = {
            str(job.candidate.network) for job in scannable if job.kind == "partial"
        }
        if force_roots and isinstance(self.prober, EarlyStopBatchProber):
            results = self.prober.probe_batch(
                [job.candidate for job in scannable], 1.0,
                force_full_scan_roots=force_roots,
            )
        else:
            results = self.prober.probe_batch(
                [job.candidate for job in scannable], 1.0
            )
        self.stats.add("prober_seconds", time.monotonic() - started)
        if len(results) != len(scannable):
            raise RuntimeError("异步扫描结果数量不完整")
        self.stats.add("probe_batch_calls")
        self.stats.add("scanned_jobs", len(scannable))
        self.stats.add(
            "mixed_batches" if kind == "mixed"
            else "screen_batches" if kind == "screen"
            else "partial_batches" if kind == "partial" else "correction_batches"
        )
        self.stats.add("screen_jobs", sum(job.kind == "screen" for job in scannable))
        self.stats.add("correction_jobs", sum(job.kind == "correction" for job in scannable))
        self.stats.add("partial_refine_jobs_scanned", sum(job.kind == "partial" for job in scannable))
        actual = getattr(self.prober, "last_summary", {})
        self.stats.add("zmap_batches", actual.get("batches", 0))
        self.stats.add("zmap_windows", actual.get("windows", 0))
        self.stats.maximum("zmap_workers", actual.get("workers", 1))
        self.stats.add("early_accept", actual.get("early_accept", 0))
        self.stats.add("early_reject", actual.get("early_reject", 0))
        self.stats.add("scanner_probes", actual.get("probes", 0))
        self.stats.add("partial_refine_fullscan_jobs", actual.get("partial_fullscan_jobs", 0))
        self._event(
            "scan_batch", kind=kind, candidates=len(scannable),
            screen_candidates=sum(job.kind == "screen" for job in scannable),
            correction_candidates=sum(job.kind == "correction" for job in scannable),
            partial_refine_candidates=sum(job.kind == "partial" for job in scannable),
            partial_fullscan_jobs=actual.get("partial_fullscan_jobs", 0),
            probe_packets=sum(result.probes for result in results),
            zmap_batches=actual.get("batches", 0),
            zmap_windows=actual.get("windows", 0),
            zmap_workers=actual.get("workers", 1),
            elapsed_seconds=time.monotonic() - started,
        )
        for job, result in zip(scannable, results):
            required = max(1, math.ceil(result.total * job.threshold))
            if isinstance(result, EarlyStopProbeResult):
                typed = EarlyStopProbeResult(
                    job.candidate, result.hits, result.total, job.threshold,
                    result.hits >= required, result.probes,
                    hit_mask=getattr(result, "hit_mask", 0),
                )
            else:
                typed = fp.ProbeResult(
                    job.candidate, result.hits, result.total, job.threshold,
                    result.hits >= required,
                )
            if not self._put(self.observations, ScanOutcome(job, typed)):
                return

    def _confirm_frp(self, context: fp.BGPContext, network: fp.IPv6Network) -> bool:
        if self.feedback.add(context, network):
            self.stats.add("new_confirmed_frps")
            return True
        return False

    def _finish_candidate(self, state: CorrectionState, confirmed: fp.IPv6Network | None) -> None:
        original = state.original
        self._corrections.pop(original.key, None)
        self.stats.add("corrected")
        if confirmed is None:
            self.feedback.record_negative(original, 0, 0, "correction_failed")
            self.stats.add("negative_candidates")
        else:
            self._confirm_frp(original.context, confirmed)
        self._candidate_terminal()

    def _request_strict(self, state: CorrectionState, probe: fp.Candidate) -> bool | None:
        key = probe.key
        if key in self._strict_observations:
            return self._strict_observations[key]
        owners = self._inflight.setdefault(key, [])
        if state.original.key not in owners:
            owners.append(state.original.key)
        if len(owners) == 1:
            self._submit(probe, "correction", self.config.correction_threshold)
        return None

    def _advance(self, state: CorrectionState) -> None:
        while not self.stop_event.is_set():
            original = state.original
            candidate = original
            if state.stage == "strict":
                observed = self._request_strict(state, original)
                if observed is None:
                    return
                state.stage = "strict_done"
                if not observed:
                    self._finish_candidate(state, None)
                    return
                state.best_len = candidate.network.prefixlen
                state.outcomes[candidate.network.prefixlen] = True
                delta = candidate.network.prefixlen - candidate.context.bgp.prefixlen
                if delta <= 0:
                    self._finish_candidate(state, candidate.network)
                    return
                state.lc = delta
                state.current_len = candidate.context.bgp.prefixlen
                state.stage = "parent"

            length = state.current_len
            if length is None or state.best_len is None:
                raise RuntimeError("矫正状态缺少 current_len 或 best_len")
            if length in state.outcomes:
                observed = state.outcomes[length]
            else:
                probe = fp.Candidate(
                    original.context, fp.prefix_at_length(original.network, length)
                )
                observed = self._request_strict(state, probe)
                if observed is None:
                    return
                state.outcomes[length] = observed
            if observed:
                state.best_len = min(state.best_len, length)
                next_len = length - state.lc
                if next_len < original.context.bgp.prefixlen:
                    confirmed = fp.prefix_at_length(original.network, state.best_len)
                    self._finish_candidate(state, confirmed)
                    return
            else:
                source_len = length + state.lc
                state.lc //= 2
                if state.lc < 1:
                    confirmed = fp.prefix_at_length(original.network, state.best_len)
                    self._finish_candidate(state, confirmed)
                    return
                next_len = source_len - state.lc
                if not original.context.bgp.prefixlen <= next_len <= original.network.prefixlen:
                    raise RuntimeError(f"l_c 状态越界: {original.key} -> /{next_len}")
            state.current_len = next_len

    @staticmethod
    def _partial_mask_indices(mask: int) -> tuple[int, ...]:
        return tuple(i for i in range(16) if mask & (1 << i))

    def _schedule_partial_children(
        self, state: PartialRefineState, parent_network: fp.IPv6Network,
        hit_indices, depth: int,
    ) -> None:
        if depth > self.config.partial_refine_max_depth:
            return
        if parent_network.prefixlen + 4 > 128:
            return
        context = state.original.context
        parent_int = int(parent_network.network_address)
        p = parent_network.prefixlen
        selected = tuple(hit_indices)[:self.config.partial_refine_max_children_per_node]
        for idx in selected:
            if not 0 <= idx <= 15:
                continue
            val = parent_int | (idx << (128 - p - 4))
            child_net = fp.IPv6Network((val, p + 4))
            if self.feedback.contains(context, child_net):
                self.stats.add("partial_refine_already_covered")
                continue
            child = fp.Candidate(context, child_net)
            key = child.key
            owners = self._partial_inflight.get(key)
            if owners is not None:
                if not any(owner_key == state.original.key for owner_key, _ in owners):
                    owners.append((state.original.key, depth))
                    state.active_nodes += 1
                continue
            if (
                self._partial_global_units_spent >= self.config.partial_refine_global_budget_units
                or self._partial_bgp_units_spent[context.key] >= self.config.partial_refine_budget_units_per_bgp
            ):
                if not state.budget_exhausted:
                    state.budget_exhausted = True
                    self.stats.add("partial_refine_budget_exhausted")
                continue
            self._partial_global_units_spent += 1
            self._partial_bgp_units_spent[context.key] += 1
            self._partial_inflight[key] = [(state.original.key, depth)]
            state.active_nodes += 1
            self.stats.add("partial_refine_jobs_scheduled")
            if not self._submit(child, "partial", self.config.correction_threshold):
                self._partial_inflight.pop(key, None)
                state.active_nodes -= 1
                state.budget_exhausted = True
                return

    def _finalize_partial_state(self, owner_key: tuple[str, str]) -> None:
        state = self._partial_states.pop(owner_key, None)
        if state is None:
            return
        self.stats.add("partial_refine_finished")
        self._event(
            "partial_refine_finished", context=state.original.context.key,
            candidate=str(state.original.network), confirmed_children=state.confirmed_children,
            budget_exhausted=state.budget_exhausted,
        )
        self._candidate_terminal()

    def _start_partial_refinement(
        self, candidate: fp.Candidate, result: EarlyStopProbeResult,
        indices: tuple[int, ...],
    ) -> None:
        state = PartialRefineState(original=candidate, hit_indices=indices)
        self._partial_states[candidate.key] = state
        self.stats.add("partial_refine_detected")
        self._event(
            "partial_refine_start", context=candidate.context.key,
            candidate=str(candidate.network), hits=result.hits, total=result.total,
            hit_indices=list(indices), probes=result.probes,
        )
        self._schedule_partial_children(state, candidate.network, indices, 1)
        if state.active_nodes == 0:
            self._finalize_partial_state(candidate.key)

    def _handle_partial(self, outcome: ScanOutcome) -> None:
        result = outcome.result
        if result is None:
            raise RuntimeError("部分响应细化结果为空")
        key = result.candidate.key
        owners = self._partial_inflight.pop(key, None)
        if not owners:
            raise RuntimeError(f"收到无归属的细化观测: {key}")
        self.stats.add("partial_refine_probe_packets", result.probes)
        self.stats.add("partial_refine_16units", result.probes / 16.0)
        context = result.candidate.context
        network = result.candidate.network
        for owner_key, depth in owners:
            state = self._partial_states.get(owner_key)
            if state is None:
                continue
            state.active_nodes -= 1
            if result.suspected:
                is_new = self._confirm_frp(context, network)
                state.confirmed_children += 1
                self.stats.add("partial_refine_confirmed_children")
                if is_new:
                    self.stats.add("partial_refine_confirmed_frps")
                self._event(
                    "partial_refine_confirmation", context=context.key,
                    parent=str(state.original.network), child=str(network), depth=depth,
                )
            elif 0 < result.hits < result.total and depth < self.config.partial_refine_max_depth:
                mask = getattr(result, "hit_mask", 0) or 0
                indices = self._partial_mask_indices(mask)
                if indices:
                    self._schedule_partial_children(state, network, indices, depth + 1)
            if state.active_nodes == 0:
                self._finalize_partial_state(owner_key)

    def _handle_screen(self, outcome: ScanOutcome) -> None:
        result = outcome.result
        if result is None:
            raise RuntimeError("初筛结果为空")
        candidate = result.candidate
        self.stats.add("probed_candidates")
        self.stats.add("candidate_probe_packets", result.probes)
        if not result.suspected:
            mask = getattr(result, "hit_mask", 0) or 0
            if (
                self.config.partial_refine_enabled
                and result.hits >= self.config.partial_refine_min_hits
                and result.hits < result.total
                and mask
            ):
                indices = self._partial_mask_indices(mask)
                if indices:
                    self.feedback.record_negative(
                        candidate, result.hits, result.total, "partial_refined"
                    )
                    self._start_partial_refinement(candidate, result, indices)
                    return
            self.feedback.record_negative(
                candidate, result.hits, result.total, "candidate_below_threshold"
            )
            self.stats.add("negative_candidates")
            self._candidate_terminal()
            return
        self.stats.add("suspected")
        required = max(1, math.ceil(result.total * self.config.correction_threshold))
        if not self.config.granularity_correction_enabled:
            if result.hits >= required:
                self.stats.add("direct_confirmations")
                self._confirm_frp(candidate.context, candidate.network)
            else:
                self.feedback.record_negative(candidate, result.hits, result.total, "strict_failed")
                self.stats.add("negative_candidates")
            self._candidate_terminal()
            return
        state = CorrectionState(candidate)
        self._corrections[candidate.key] = state
        if result.hits >= required:
            self._strict_observations[candidate.key] = True
        self._advance(state)

    def _handle_correction(self, outcome: ScanOutcome) -> None:
        result = outcome.result
        if result is None:
            raise RuntimeError("矫正结果为空")
        key = result.candidate.key
        owners = self._inflight.pop(key, None)
        if not owners:
            raise RuntimeError(f"收到无归属的矫正观测: {key}")
        self._strict_observations[key] = result.suspected
        self.stats.add("correction_probe_packets", result.probes)
        self.stats.add("correction_steps")
        for owner in owners:
            state = self._corrections.get(owner)
            if state is not None:
                self._advance(state)

    def _corrector_loop(self) -> None:
        while not self.stop_event.is_set() and not self.progress.complete.is_set():
            try:
                outcome = self.observations.get(timeout=0.05)
            except queue.Empty:
                continue
            correction_started = time.monotonic()
            if outcome.late_suppressed:
                self._candidate_terminal()
            elif outcome.job.kind == "screen":
                self._handle_screen(outcome)
            elif outcome.job.kind == "partial":
                self._handle_partial(outcome)
            else:
                self._handle_correction(outcome)
            self.stats.add("corrector_seconds", time.monotonic() - correction_started)

    def _write_outputs(self, started: float) -> dict:
        write_candidate_trace(
            self.output_dir / "candidate_trace.jsonl",
            ((state.context, state.candidate_order) for state in self.states.values()),
        )
        records = []
        for state in self.states.values():
            for network in self.feedback.networks(state.context):
                records.append((state.context, network))
        records = list({(context.key, str(network)): (context, network) for context, network in records}.values())
        final = sorted({str(network) for _, network in records})
        fp.atomic_write(self.output_dir / "final.txt", "".join(line + "\n" for line in final))
        temporary = tempfile.NamedTemporaryFile(
            mode="w", delete=False, dir=self.output_dir, suffix=".csv", encoding="utf-8", newline=""
        )
        try:
            with temporary as output:
                writer = csv.writer(output)
                writer.writerow(["active_type", "asnum", "bgp_prefix", "confirmed_frp"])
                for context, network in sorted(
                    records, key=lambda item: (item[0].active_type, item[0].asnum, str(item[1]))
                ):
                    writer.writerow([context.active_type, context.asnum, context.bgp, network])
            os.replace(temporary.name, self.output_dir / "confirmed_frp.csv")
        except Exception:
            os.unlink(temporary.name)
            raise
        remaining, fully_covered, _ = self.feedback.remaining_space(self.contexts)
        totals = self.stats.snapshot()
        summary = {
            "complete": True,
            "architecture": "mixed_dual_worker_trie_feedback_v3",
            "contexts": len(self.states),
            "confirmed_frps": len(records),
            "unique_output_prefixes": len(final),
            "remaining_space_est": remaining,
            "remaining_space_definition": "1 - union(confirmed FRP space) / union(input BGP space)",
            "fully_suppressed_bgp": fully_covered,
            "configuration": asdict(self.config),
            "timing_seconds": {
                "total": time.monotonic() - started,
                "generation": totals.get("generation_seconds", 0.0),
                "prober": totals.get("prober_seconds", 0.0),
                "corrector": totals.get("corrector_seconds", 0.0),
                "overlap_note": "各阶段 busy 时间可重叠，不能相加作为总耗时",
            },
            "totals": totals,
            "granularity_correction": {
                "enabled": self.config.granularity_correction_enabled,
                "direct_confirmations": totals.get("direct_confirmations", 0),
                "correction_jobs": totals.get("correction_jobs", 0),
                "correction_probe_packets": totals.get("correction_probe_packets", 0),
            },
            "partial_refinement": {
                "enabled": self.config.partial_refine_enabled,
                "detected_candidates": totals.get("partial_refine_detected", 0),
                "jobs_scheduled": totals.get("partial_refine_jobs_scheduled", 0),
                "jobs_scanned": totals.get("partial_refine_jobs_scanned", 0),
                "confirmed_children": totals.get("partial_refine_confirmed_children", 0),
                "new_confirmed_frps": totals.get("partial_refine_confirmed_frps", 0),
                "probe_packets": totals.get("partial_refine_probe_packets", 0),
                "actual_16pack_units": totals.get("partial_refine_probe_packets", 0) / 16.0,
                "reserved_budget_units": self._partial_global_units_spent,
                "global_budget_units": self.config.partial_refine_global_budget_units,
                "per_bgp_budget_units": self.config.partial_refine_budget_units_per_bgp,
                "budget_exhausted_states": totals.get("partial_refine_budget_exhausted", 0),
                "finished_states": totals.get("partial_refine_finished", 0),
                "fullscan_screen_jobs": totals.get("partial_refine_fullscan_jobs", 0),
                "fullscan_budget_units": self.config.partial_fullscan_budget_units,
                "fullscan_max_suffix_bits": self.config.partial_fullscan_max_suffix_bits,
            },
            "progress": self.progress.snapshot(),
            "done_reason_counts": dict(Counter(
                state.done_reason or "active" for state in self.states.values()
            )),
            "states": [
                {
                    "context": state.context.key,
                    "generated": state.generated,
                    "generation_attempts": state.generation_attempts,
                    "done_reason": state.done_reason,
                    "idle_passes": state.idle_rounds,
                    "attempted": len(state.attempted),
                }
                for state in self.states.values()
            ],
        }
        fp.atomic_write(
            self.output_dir / "summary.json",
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        )
        return summary

    def run(self) -> dict:
        started = time.monotonic()
        self._events = EventWriter(self.output_dir / "events.jsonl")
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
            if self._errors:
                raise RuntimeError(f"异步流水线失败: {self._errors}")
            summary = self._write_outputs(started)
            self._event("run_complete", confirmed_frps=summary["confirmed_frps"], totals=summary["totals"])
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
    parser.add_argument(
        "--max-generation-attempts", type=int, default=0,
        help="非 fixed-raw 候选配额模式下每 BGP 最大原始生成尝试次数（拒绝重采样上限）；0 表示沿用旧版连续空轮早停",
    )
    parser.add_argument("--max-idle-passes", type=int, default=16)
    parser.add_argument("--generation-group-size", type=int, default=512)
    parser.add_argument("--scan-batch-candidates", type=int, default=10000)
    parser.add_argument("--scan-max-wait", type=float, default=2.0)
    parser.add_argument("--queue-capacity", type=int, default=20000)
    parser.set_defaults(mixed_scan=True, decode_dedup=True, kv_cache=False)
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
    parser.add_argument("--candidate-threshold", type=float, default=0.75)
    parser.add_argument("--correction-threshold", type=float, default=1.0)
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
    AsyncConfig(
        per_bgp_budget=args.per_bgp_budget,
        max_generation_attempts=args.max_generation_attempts,
        candidate_threshold=args.candidate_threshold,
        correction_threshold=args.correction_threshold,
        granularity_correction_enabled=args.granularity_correction,
        generation_group_size=args.generation_group_size,
        max_idle_passes=args.max_idle_passes,
        scan_batch_candidates=args.scan_batch_candidates,
        scan_max_wait=args.scan_max_wait,
        queue_capacity=args.queue_capacity,
        mixed_scan=args.mixed_scan,
        zmap_workers=args.zmap_workers,
        decode_dedup=args.decode_dedup,
        partial_refine_enabled=args.partial_refine,
        partial_refine_min_hits=args.partial_refine_min_hits,
        partial_refine_max_depth=args.partial_refine_max_depth,
        partial_refine_max_children_per_node=args.partial_refine_max_children_per_node,
        partial_refine_budget_units_per_bgp=args.partial_refine_budget_units_per_bgp,
        partial_refine_global_budget_units=args.partial_refine_global_budget_units,
        partial_fullscan_budget_units=args.partial_fullscan_budget_units if args.partial_refine else 0,
        partial_fullscan_max_suffix_bits=args.partial_fullscan_max_suffix_bits,
    )
    return args


def main() -> None:
    args = parse_args()
    root = args.gungnir_root.resolve()
    contexts = fp.read_contexts(args.input)
    work_dir = args.output_dir / args.run_id
    work_dir.mkdir(parents=True, exist_ok=False)
    generator_class = TrieDedupGenerator if args.decode_dedup else fp.GungnirModelGenerator
    generator = generator_class(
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
    prober = EarlyStopBatchProber(
        root=root,
        local_ipv6=args.local_ipv6,
        generated_folder=work_dir / "generated",
        zmap_folder=work_dir / "zmap",
        interface=args.interface,
        dns_domain=args.dns_domain,
        batch_rate=args.batch_rate,
        bgp_rate=args.bgp_rate,
        as_rate=args.as_rate,
        batch_targets=args.batch_targets,
        zmap_workers=args.zmap_workers,
        zmap_path=args.zmap_path,
        partial_fullscan_budget_units=args.partial_fullscan_budget_units if args.partial_refine else 0,
        partial_fullscan_max_suffix_bits=args.partial_fullscan_max_suffix_bits,
    )
    config = AsyncConfig(
        per_bgp_budget=args.per_bgp_budget,
        max_generation_attempts=args.max_generation_attempts,
        candidate_threshold=args.candidate_threshold,
        correction_threshold=args.correction_threshold,
        granularity_correction_enabled=args.granularity_correction,
        generation_group_size=args.generation_group_size,
        max_idle_passes=args.max_idle_passes,
        scan_batch_candidates=args.scan_batch_candidates,
        scan_max_wait=args.scan_max_wait,
        queue_capacity=args.queue_capacity,
        mixed_scan=args.mixed_scan,
        zmap_workers=args.zmap_workers,
        decode_dedup=args.decode_dedup,
        partial_refine_enabled=args.partial_refine,
        partial_refine_min_hits=args.partial_refine_min_hits,
        partial_refine_max_depth=args.partial_refine_max_depth,
        partial_refine_max_children_per_node=args.partial_refine_max_children_per_node,
        partial_refine_budget_units_per_bgp=args.partial_refine_budget_units_per_bgp,
        partial_refine_global_budget_units=args.partial_refine_global_budget_units,
        partial_fullscan_budget_units=args.partial_fullscan_budget_units if args.partial_refine else 0,
        partial_fullscan_max_suffix_bits=args.partial_fullscan_max_suffix_bits,
    )
    summary = AsyncFeedbackPipeline(contexts, generator, prober, config, work_dir).run()
    print(json.dumps({
        "work_dir": str(work_dir), "complete": summary["complete"],
        "confirmed_frps": summary["confirmed_frps"], "totals": summary["totals"],
        "timing_seconds": summary["timing_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
