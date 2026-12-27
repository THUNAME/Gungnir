#!/usr/bin/env python3
"""逐前缀懒惰采样、阈值提前终止与均衡双 worker 扫描原型。"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EarlyStopProbeResult:
    candidate: object
    hits: int
    total: int
    threshold: float
    suspected: bool
    sent: int
    hit_mask: int = 0

    @property
    def ratio(self) -> float:
        return self.hits / self.total if self.total else 0.0

    @property
    def probes(self) -> int:
        # total 是阈值分母；probes 才是实际发包数。
        return self.sent


class EarlyStopBatchProber:
    def __init__(
        self, root: Path, local_ipv6: str, generated_folder: Path, zmap_folder: Path,
        interface: str, dns_domain: str, batch_rate: int, bgp_rate: float,
        as_rate: float, batch_targets: int, zmap_workers: int = 2,
        zmap_path: str | None = None, pipeline_hook=None,
        partial_fullscan_budget_units: int = 0,
        partial_fullscan_max_suffix_bits: int = 8,
    ) -> None:
        if zmap_workers not in (1, 2):
            raise ValueError("zmap_workers 只能为 1 或 2")
        if partial_fullscan_budget_units < 0 or partial_fullscan_max_suffix_bits < 0:
            raise ValueError("partial fullscan 预算/后缀阈值不能为负")
        root = root.resolve()
        sys.path.insert(0, str(root))
        self.retain_scan_files = os.environ.get("GUNGNIR_RETAIN_SCAN_FILES") == "1"
        retaining_runtime = None
        if self.retain_scan_files:
            runtime_path = Path(__file__).with_name("zmapv6_runtime_retaining.py")
            spec = importlib.util.spec_from_file_location("zmapv6_runtime", runtime_path)
            retaining_runtime = importlib.util.module_from_spec(spec)
            sys.modules["zmapv6_runtime"] = retaining_runtime
            spec.loader.exec_module(retaining_runtime)
        import adaptive_probe as adaptive
        import pyasn
        if retaining_runtime is not None:
            adaptive.make_zmapv6_scanner = retaining_runtime.make_zmapv6_scanner

        self.adaptive = adaptive
        self.zmap_workers = zmap_workers
        self.batch_rate = batch_rate
        self.bgp_rate = bgp_rate
        self.as_rate = as_rate
        self.batch_targets = batch_targets or 100000
        self.pipeline_hook = pipeline_hook
        self.dynamic_window = True
        self.burst_after_first_hit = True
        self.min_window = 0.1
        self.last_summary = {}
        self.partial_fullscan_budget_units = int(partial_fullscan_budget_units)
        self.partial_fullscan_max_suffix_bits = int(partial_fullscan_max_suffix_bits)
        self._partial_fullscan_units_remaining = self.partial_fullscan_budget_units
        self._partial_fullscan_seen: set[str] = set()
        self._submission_lock = threading.Lock()
        self._current_submissions = []
        self._next_window_start = 0.0
        resolved = zmap_path or os.environ.get("GUNGNIR_ZMAP_PATH") or shutil.which("zmap")
        if not resolved or not os.path.isfile(resolved) or not os.access(resolved, os.X_OK):
            raise RuntimeError("找不到可执行 ZMap；请设置 GUNGNIR_ZMAP_PATH 或 --zmap-path")
        self.generated_archive = Path(generated_folder) / "archive"
        self.zmap_archive = Path(zmap_folder) / "archive"
        self.manifest_path = self.generated_archive / "batch_manifest.jsonl"
        self.config = {
            "zmap_path": str(resolved),
            "generated_folder_path": str(generated_folder),
            "zmap_folder_path": str(zmap_folder),
            "local_ipv6": local_ipv6,
            "interface": interface,
            "dns_domain": dns_domain,
            "bgp_db": pyasn.pyasn(str(root / "data/latestv6.dat")),
        }

    def _make_pipeline(self, threshold: float, protocol: str | None = None, port: int | None = None):
        adaptive = self.adaptive
        outer = self
        pipeline_config = dict(self.config)
        if protocol is not None:
            pipeline_config["protocol"] = protocol
        if port is not None:
            pipeline_config["port"] = int(port)

        class BalancedAdaptiveFrpPipeline(adaptive.AdaptiveFrpPipeline):
            def run(self, prefix_set):
                self.pending_target_queue = {}
                self.inflight_targets = Counter()
                return super().run(prefix_set)

            def _enqueue_one(self, root):
                state = self.states[root]
                queue = self.pending_target_queue.setdefault(root, self.adaptive_deque())
                next_index = state.sent + len(queue)
                if next_index >= state.total:
                    return False
                address = adaptive._sample_address(state.network_int, state.prefix_len, next_index)
                asn, bgp_prefix = self.bgp_db.lookup(address)
                bgp_key = bgp_prefix or f"unmatched-bgp:{root}"
                as_key = str(asn) if asn is not None else f"unmatched-as:{root}"
                queue.append(adaptive.Target(root, address, bgp_key, as_key))
                state.next_address = address
                state.next_bgp_key = bgp_key
                state.next_as_key = as_key
                self.groups.setdefault(bgp_key, self.adaptive_deque()).append(root)
                return True

            def _enqueue(self, root):
                if not self._enqueue_one(root):
                    return
                if root in getattr(self, "force_full_scan_roots", ()):
                    while self._enqueue_one(root):
                        pass

            def adaptive_deque(self, iterable=()):
                from collections import deque
                return deque(iterable)

            def _take_targets(self, capacity, bgp_quota, bgp_remaining, as_quota, as_remaining):
                records = []
                keys = self.adaptive_deque(self.groups)
                while keys and len(records) < capacity:
                    bgp_key = keys.popleft()
                    group = self.groups.get(bgp_key)
                    if not group:
                        continue
                    if bgp_remaining.get(bgp_key, bgp_quota) <= 0:
                        continue
                    root = group[0]
                    state = self.states[root]
                    as_key = state.next_as_key
                    if as_quota is not None and as_remaining.get(as_key, as_quota) <= 0:
                        continue
                    group.popleft()
                    queue = self.pending_target_queue[root]
                    target = queue.popleft()
                    state.sent += 1
                    if queue:
                        state.next_address = queue[0].address
                        state.next_as_key = queue[0].as_key
                    else:
                        state.next_address = None
                        state.next_bgp_key = None
                        state.next_as_key = None
                    records.append(target)
                    bgp_remaining[bgp_key] = bgp_remaining.get(bgp_key, bgp_quota) - 1
                    if as_quota is not None:
                        as_remaining[as_key] = as_remaining.get(as_key, as_quota) - 1
                    if group:
                        keys.append(bgp_key)
                return records

            def _produce_window(self, worker_ids):
                if not worker_ids or not self._has_pending():
                    return []
                pending_targets = sum(len(group) for group in self.groups.values())
                if self.dynamic_window:
                    planned = min(self.batch_targets, pending_targets)
                    global_time = planned / self.scan_rate_bps if self.scan_rate_bps else 0.0
                    max_bgp = max(len(group) for group in self.groups.values())
                    as_counts = Counter()
                    if self.as_rate_pps:
                        for group in self.groups.values():
                            for root in group:
                                as_counts[self.states[root].next_as_key] += 1
                    self.window_seconds = max(
                        self.min_window,
                        global_time,
                        max_bgp / self.bgp_rate_pps,
                        max(as_counts.values(), default=0) / self.as_rate_pps if self.as_rate_pps else 0.0,
                    )
                global_remaining = (
                    max(1, int(self.scan_rate_bps * self.window_seconds))
                    if self.scan_rate_bps else None
                )
                bgp_quota = max(1, int(self.bgp_rate_pps * self.window_seconds))
                as_quota = (
                    max(1, int(self.as_rate_pps * self.window_seconds))
                    if self.as_rate_pps else None
                )
                batches = []
                worker_count = max(1, len(worker_ids))
                shared_bgp_remaining = {}
                shared_as_remaining = {}
                # 容量按目标数均衡，防止不同 BGP 的场景全部由首个 worker 取走。
                window_capacity = min(self.batch_targets, pending_targets)
                balanced_capacity = max(1, math.ceil(window_capacity / worker_count))
                for worker_id in worker_ids:
                    if (
                        global_remaining is not None and global_remaining <= 0
                    ) or not self._has_pending():
                        break
                    capacity = self.batch_targets or balanced_capacity
                    capacity = min(capacity, balanced_capacity)
                    if global_remaining is not None:
                        capacity = min(capacity, global_remaining)
                    records = self._take_targets(
                        capacity, bgp_quota, shared_bgp_remaining, as_quota, shared_as_remaining,
                    )
                    if not records:
                        continue
                    for target in records:
                        self.inflight_targets[target.root] += 1
                    rate_pps = max(1, int(len(records) / self.window_seconds))
                    if self.scan_rate_bps:
                        rate_pps = min(self.scan_rate_bps, rate_pps)
                    batch = self.producer.produce_targets(
                        targets=records,
                        batch_id=self._next_batch_id,
                        worker_id=worker_id,
                        rate_pps=rate_pps,
                        window_seconds=self.window_seconds,
                    )
                    self._next_batch_id += 1
                    batches.append(batch)
                    if global_remaining is not None:
                        global_remaining -= len(records)
                return batches

            def _process_future(self, future, futures):
                batch = futures.pop(future)
                active = future.result()
                scheduled = set()
                for target in batch.targets:
                    scheduled.add(target.root)
                    self.inflight_targets[target.root] -= 1
                    if target.address in active:
                        state = self.states[target.root]
                        state.hits += 1
                        try:
                            idx = adaptive._sample_index(state.network_int, state.prefix_len, target.address)
                            state.hit_mask |= 1 << idx
                        except Exception:
                            pass
                force_roots = getattr(self, "force_full_scan_roots", ())
                for root in scheduled:
                    if self.inflight_targets[root]:
                        continue
                    state = self.states[root]
                    forced = root in force_roots
                    remaining = state.total - state.sent
                    complete = state.sent == state.total
                    enough = state.hits >= state.required
                    impossible = state.hits + remaining < state.required
                    early_enabled = self.early_stop and not forced
                    if early_enabled and enough:
                        self._frp_set.add(root)
                        self._early_accept += 1
                    elif early_enabled and impossible:
                        self._early_reject += 1
                    elif complete:
                        if enough:
                            self._frp_set.add(root)
                    else:
                        self._enqueue(root)
                        if forced:
                            # 部分响应捕获：在当前周期补齐 16 个 nibble 样本。
                            for _ in range(state.total - state.sent):
                                self._enqueue(root)
                        elif self.burst_after_first_hit and self.response_threshold >= 1.0 and state.hits:
                            # 首包已响应：剩余样本一起排队，避免 16/16 固定拖满 16 窗。
                            for _ in range(1, state.total - state.sent):
                                self._enqueue(root)
                print(
                    f"Online batch {batch.batch_id}: worker={batch.worker_id}; "
                    f"targets={batch.address_count}; rate={batch.rate_pps} pps; "
                    f"elapsed={time.monotonic() - batch.submitted_at:.3f}s; "
                    f"window={batch.window_seconds:.3f}s; "
                    f"pending_prefixes={sum(state.next_address is not None for state in self.states.values())}; "
                    f"pending_samples={sum(state.total-state.sent for state in self.states.values() if state.next_address is not None)}",
                    flush=True,
                )

        pipeline = BalancedAdaptiveFrpPipeline(
            pipeline_config,
            response_threshold=threshold,
            scan_rate_bps=self.batch_rate,
            bgp_rate_pps=self.bgp_rate,
            batch_targets=self.batch_targets,
            as_rate_pps=self.as_rate,
            zmap_workers=self.zmap_workers,
            early_stop=True,
        )
        pipeline.dynamic_window = self.dynamic_window
        pipeline.burst_after_first_hit = self.burst_after_first_hit
        pipeline.min_window = self.min_window
        if self.pipeline_hook is not None:
            self.pipeline_hook(pipeline)

        class RecordingConsumer:
            def __init__(self, backend):
                self.backend = backend
                if outer.retain_scan_files:
                    outer.generated_archive.mkdir(parents=True, exist_ok=True)
                    outer.zmap_archive.mkdir(parents=True, exist_ok=True)
                    original_start = backend._start_scanning

                    def preserving_start(config):
                        try:
                            return original_start(config)
                        finally:
                            for key, archive in (
                                ("generated_address_path", outer.generated_archive),
                                ("zmap_result_path", outer.zmap_archive),
                            ):
                                source = Path(config[key])
                                if source.exists():
                                    shutil.copy2(source, archive / source.name)
                            metadata = Path(config["zmap_result_path"] + ".metadata.json")
                            if metadata.exists():
                                shutil.copy2(metadata, outer.zmap_archive / metadata.name)

                    backend._start_scanning = preserving_start

            def scan(self, batch):
                with outer._submission_lock:
                    outer._current_submissions.append(batch.submitted_at)
                    if outer.retain_scan_files:
                        record = {
                            "batch_id": batch.batch_id,
                            "worker_id": batch.worker_id,
                            "rate_pps": batch.rate_pps,
                            "window_seconds": batch.window_seconds,
                            "submitted_at": batch.submitted_at,
                            "address_file": batch.address_path.name,
                            "result_file": batch.result_path.name,
                            "targets": [
                                {
                                    "root": target.root,
                                    "address": target.address,
                                    "bgp_key": target.bgp_key,
                                    "as_key": target.as_key,
                                }
                                for target in batch.targets
                            ],
                        }
                        with outer.manifest_path.open("a", encoding="utf-8") as output:
                            output.write(json.dumps(record, ensure_ascii=False) + "\n")
                return self.backend.scan(batch)

        pipeline.consumers = [RecordingConsumer(consumer) for consumer in pipeline.consumers]
        pipeline.consumer = pipeline.consumers[0]
        return pipeline

    def probe_batch(self, candidates, threshold: float, force_full_scan_roots=None):
        candidates = list(candidates)
        if not candidates:
            self.last_summary = {
                "batches": 0, "windows": 0, "workers": self.zmap_workers,
                "probes": 0, "early_accept": 0, "early_reject": 0,
                "partial_fullscan_jobs": 0,
                "partial_fullscan_budget_remaining": self._partial_fullscan_units_remaining,
            }
            return []
        from feedback_frp_pipeline import scan_type

        groups: dict[tuple[str, int], list[tuple[int, object]]] = {}
        for index, candidate in enumerate(candidates):
            groups.setdefault(scan_type(candidate.context.active_type), []).append((index, candidate))
        results: list[EarlyStopProbeResult | None] = [None] * len(candidates)
        summary = Counter()
        seen = set()
        for (protocol, port), indexed_candidates in groups.items():
            group_candidates = [candidate for _, candidate in indexed_candidates]
            pipeline = self._make_pipeline(threshold, protocol=protocol, port=port)
            forced_roots = set(force_full_scan_roots or ())
            extra_fullscan = 0
            remaining_budget = self._partial_fullscan_units_remaining
            if self.partial_fullscan_budget_units > 0 and remaining_budget > 0:
                buckets = [[] for _ in range(self.partial_fullscan_max_suffix_bits + 1)]
                for candidate in group_candidates:
                    root = str(candidate.network)
                    if root in forced_roots or root in self._partial_fullscan_seen:
                        continue
                    suffix_bits = candidate.network.prefixlen - candidate.context.bgp.prefixlen
                    if 0 <= suffix_bits <= self.partial_fullscan_max_suffix_bits:
                        buckets[suffix_bits].append(root)
                for bucket in buckets:
                    for root in bucket:
                        if remaining_budget <= 0:
                            break
                        if root in forced_roots or root in self._partial_fullscan_seen:
                            continue
                        forced_roots.add(root)
                        self._partial_fullscan_seen.add(root)
                        remaining_budget -= 1
                        extra_fullscan += 1
                    if remaining_budget <= 0:
                        break
            self._partial_fullscan_units_remaining = remaining_budget
            summary["partial_fullscan_jobs"] += extra_fullscan
            pipeline.force_full_scan_roots = forced_roots
            delay = self._next_window_start - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._current_submissions = []
            try:
                frp_set = pipeline.run([str(candidate.network) for candidate in group_candidates])
            finally:
                with self._submission_lock:
                    submissions = list(self._current_submissions)
                if submissions:
                    self._next_window_start = max(submissions) + pipeline.window_seconds
            native = pipeline.summary()
            with self._submission_lock:
                windows = len(set(self._current_submissions))
            summary["batches"] += native["total_batches"]
            summary["windows"] += windows
            summary["workers"] = max(summary["workers"], native["workers"])
            summary["probes"] += native["probes"]
            summary["early_accept"] += native["early_accept"]
            summary["early_reject"] += native["early_reject"]
            summary["state_sent"] += sum(state.sent for state in pipeline.states.values())
            for index, candidate in indexed_candidates:
                key = str(candidate.network)
                state = pipeline.states.get(key)
                if state is None:
                    raise RuntimeError(f"提前停止扫描器缺少结果: {candidate.key}")
                # 相同父网只计一次实际发包，后续 owner 复用同一观测。
                sent = state.sent if key not in seen else 0
                seen.add(key)
                results[index] = EarlyStopProbeResult(
                    candidate=candidate,
                    hits=state.hits,
                    total=state.total,
                    threshold=threshold,
                    suspected=key in frp_set,
                    sent=sent,
                    hit_mask=getattr(state, "hit_mask", 0),
                )
        self.last_summary = {
            "batches": summary["batches"],
            "windows": summary["windows"],
            "workers": summary["workers"] or self.zmap_workers,
            "window_seconds": pipeline.window_seconds,
            "probes": summary["probes"],
            "early_accept": summary["early_accept"],
            "early_reject": summary["early_reject"],
            "state_sent": summary["state_sent"],
            "partial_fullscan_jobs": summary["partial_fullscan_jobs"],
            "partial_fullscan_budget_remaining": self._partial_fullscan_units_remaining,
            "target_batch_addresses": self.batch_targets,
            "dynamic_window": pipeline.dynamic_window,
            "burst_after_first_hit": pipeline.burst_after_first_hit,
        }
        if any(result is None for result in results):
            raise RuntimeError("提前停止扫描结果不完整")
        return results
