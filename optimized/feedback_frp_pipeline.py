#!/usr/bin/env python3
"""独立的反馈驱动闭环 FRP 探测流水线。

只导入现有 Gungnir 的模型、地址生成和 ZMap 工具，不修改原有文件。
输入兼容现有 Target_*.csv 六列格式，也接受第五列为 IPv6/CIDR 的同类 CSV。
"""
from __future__ import annotations

import argparse
import csv
import ipaddress
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Protocol

IPv6Network = ipaddress.IPv6Network
_PREFIX_MASKS = tuple(((1 << n) - 1) << (128 - n) for n in range(129))


def canonical_network(value: str | IPv6Network) -> IPv6Network:
    network = ipaddress.ip_network(value, strict=False)
    if network.version != 6:
        raise ValueError(f"仅支持 IPv6 前缀: {value}")
    return network


def prefix_at_length(prefix: IPv6Network, length: int) -> IPv6Network:
    if not 0 <= length <= 128:
        raise ValueError(f"非法 IPv6 前缀长度: {length}")
    value = int(prefix.network_address) & _PREFIX_MASKS[length]
    return IPv6Network((value, length))


def scan_type(active_type: str) -> tuple[str, int]:
    normalized = active_type.upper().replace("_", "").replace("-", "")
    if normalized == "ICMPV6":
        return "icmp", 0
    for protocol in ("TCP", "UDP"):
        if normalized.startswith(protocol) and normalized[len(protocol):].isdigit():
            port = int(normalized[len(protocol):])
            if not 1 <= port <= 65535:
                raise ValueError(f"协议端口越界: {active_type}")
            return protocol.lower(), port
    raise ValueError(f"无法识别 active_type: {active_type}")


@dataclass(frozen=True)
class BGPContext:
    asnum: str
    org_name: str
    category: str
    sub_category: str
    bgp: IPv6Network
    active_type: str

    @property
    def key(self) -> str:
        return f"{self.active_type}|{self.asnum}|{self.bgp}"

    @property
    def bgp_bits(self) -> str:
        value = int(self.bgp.network_address)
        return format(value, "0128b")[:self.bgp.prefixlen]

    def model_row(self) -> list[str]:
        return [
            self.asnum, self.org_name, self.category, self.sub_category,
            self.bgp_bits, self.active_type,
        ]


@dataclass(frozen=True)
class Candidate:
    context: BGPContext
    network: IPv6Network
    log_prior: float = 0.0

    @property
    def key(self) -> tuple[str, str]:
        return self.context.key, str(self.network)


@dataclass(frozen=True)
class ProbeResult:
    candidate: Candidate
    hits: int
    total: int
    threshold: float
    suspected: bool

    @property
    def ratio(self) -> float:
        return self.hits / self.total if self.total else 0.0

    @property
    def probes(self) -> int:
        return self.total


@dataclass(frozen=True)
class CorrectionResult:
    original: Candidate
    confirmed: IPv6Network | None
    probes: int
    steps: int


class Generator(Protocol):
    def generate(
        self, contexts: list[BGPContext], count_per_context: int
    ) -> dict[str, list[Candidate]]:
        ...


class Prober(Protocol):
    def probe_batch(
        self, candidates: Iterable[Candidate], threshold: float
    ) -> list[ProbeResult]:
        ...


class FeedbackIndex:
    """确认区域按前缀长度建立整数索引；负例只记录，不做区域抑制。"""

    def __init__(self) -> None:
        self._by_length: dict[str, dict[int, set[int]]] = {}
        self._networks: dict[str, set[IPv6Network]] = {}
        self.negatives: dict[tuple[str, str], tuple[int, int, str]] = {}

    def add(self, context: BGPContext, network: IPv6Network) -> bool:
        network = canonical_network(network)
        exact = self._networks.setdefault(context.key, set())
        is_new = network not in exact
        exact.add(network)
        lengths = self._by_length.setdefault(context.key, {})
        lengths.setdefault(network.prefixlen, set()).add(int(network.network_address))
        return is_new

    def contains(self, context: BGPContext, candidate: IPv6Network) -> bool:
        lengths = self._by_length.get(context.key)
        if not lengths:
            return False
        address = int(candidate.network_address)
        for length, networks in lengths.items():
            if length <= candidate.prefixlen:
                if (address & _PREFIX_MASKS[length]) in networks:
                    return True
        return False

    def record_negative(
        self, candidate: Candidate, hits: int, total: int, reason: str
    ) -> None:
        self.negatives[candidate.key] = (hits, total, reason)

    def networks(self, context: BGPContext) -> set[IPv6Network]:
        return set(self._networks.get(context.key, set()))

    def remaining_space(
        self, contexts: Iterable[BGPContext]
    ) -> tuple[float, int, dict[str, float]]:
        total_space = 0
        covered_space = 0
        fully_covered = 0
        per_context: dict[str, float] = {}
        for context in contexts:
            bgp_start = int(context.bgp.network_address)
            bgp_end = int(context.bgp.broadcast_address)
            size = bgp_end - bgp_start + 1
            intervals = []
            for network in self._networks.get(context.key, set()):
                start = max(bgp_start, int(network.network_address))
                end = min(bgp_end, int(network.broadcast_address))
                if start <= end:
                    intervals.append((start, end))
            intervals.sort()
            covered = 0
            current_start = current_end = None
            for start, end in intervals:
                if current_end is None:
                    current_start, current_end = start, end
                elif start <= current_end + 1:
                    current_end = max(current_end, end)
                else:
                    covered += current_end - current_start + 1
                    current_start, current_end = start, end
            if current_end is not None:
                covered += current_end - current_start + 1
            remaining = max(0.0, 1.0 - covered / size)
            per_context[context.key] = remaining
            fully_covered += int(covered == size)
            total_space += size
            covered_space += covered
        aggregate = 1.0 if total_space == 0 else max(0.0, 1.0 - covered_space / total_space)
        return aggregate, fully_covered, per_context


class StaticGenerator:
    """离线测试后端；每个上下文按队列依次提供候选。"""

    def __init__(self, values: dict[str, Iterable[str]]) -> None:
        self.values = {key: deque(items) for key, items in values.items()}

    def generate(
        self, contexts: list[BGPContext], count_per_context: int
    ) -> dict[str, list[Candidate]]:
        output: dict[str, list[Candidate]] = {}
        for context in contexts:
            queue = self.values.setdefault(context.key, deque())
            output[context.key] = []
            for _ in range(count_per_context):
                if not queue:
                    break
                output[context.key].append(
                    Candidate(context, canonical_network(queue.popleft()))
                )
        return output


class GungnirModelGenerator:
    """常驻模型的小批量生成器，保留候选与 BGP 上下文的对应关系。"""

    def __init__(
        self, root: Path, model_path: Path, dataset: Path, device_name: str,
        batch_size: int, max_length: int, top_p: float, temperature: float, seed: int,
        use_kv_cache: bool = False,
    ) -> None:
        root = root.resolve()
        sys.path.insert(0, str(root))
        import torch
        from Config import config as base_config
        from Tokendict import Tokendict
        from load_data import tokenize_test_data
        from model_v2 import load_model

        self.torch = torch
        self.tokenize = tokenize_test_data
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_kv_cache = use_kv_cache
        self.top_p = top_p
        self.temperature = temperature
        self.device = torch.device(
            "cuda" if device_name == "auto" and torch.cuda.is_available()
            else "cpu" if device_name == "auto" else device_name
        )
        torch.manual_seed(seed)
        config = dict(base_config)
        config["dataset"] = str(dataset)
        tokendict = Tokendict(config=config)
        tokendict.load_csv_data(config=config)
        self.vocab = tokendict.vocab
        self.model = load_model(config, tokendict)
        weights = str(model_path)
        try:
            state = torch.load(weights, map_location=self.device, weights_only=True)
        except TypeError:
            state = torch.load(weights, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def _sample(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        torch = self.torch
        probabilities = torch.softmax(logits / self.temperature, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probabilities, dim=-1, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = (cumulative - sorted_probs) > self.top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        selected = torch.multinomial(sorted_probs, 1)
        selected_probs = sorted_probs.gather(1, selected).clamp_min(1e-45)
        tokens = sorted_indices.gather(1, selected)
        return tokens, selected_probs.log().squeeze(1)

    def _decode(
        self, generated: list[int], context: BGPContext, log_prior: float
    ) -> Candidate | None:
        suffix = []
        for token in generated:
            if token == self.vocab["END_TOKEN"]:
                break
            if token not in (0, 1):
                return None
            suffix.append(str(token))
        bits = context.bgp_bits + "".join(suffix)
        if not context.bgp.prefixlen <= len(bits) <= 128:
            return None
        if len(bits) == 0:
            network = IPv6Network((0, 0))
        else:
            value = int(bits, 2) << (128 - len(bits))
            network = IPv6Network((value, len(bits)))
        if not network.subnet_of(context.bgp):
            return None
        return Candidate(context, network, log_prior)

    def generate(
        self, contexts: list[BGPContext], count_per_context: int
    ) -> dict[str, list[Candidate]]:
        if count_per_context <= 0:
            return {context.key: [] for context in contexts}
        torch = self.torch
        rows: list[list[int]] = []
        owners: list[BGPContext] = []
        for context in contexts:
            tokenized = self.tokenize(context.model_row(), self.vocab)
            for _ in range(count_per_context):
                rows.append(tokenized)
                owners.append(context)
        output: dict[str, list[Candidate]] = {context.key: [] for context in contexts}
        from torch.nn.utils.rnn import pad_sequence

        if self.use_kv_cache:
            from kv_incremental import prefill_causal, incremental_step
            for offset in range(0, len(rows), self.batch_size):
                batch_rows = rows[offset:offset + self.batch_size]
                batch_owners = owners[offset:offset + self.batch_size]
                sequences = [
                    torch.cat([torch.tensor([2], dtype=torch.long), torch.tensor(row, dtype=torch.long)])
                    for row in batch_rows
                ]
                reversed_sequences = [sequence.flip(0) for sequence in sequences]
                padded = pad_sequence(reversed_sequences, batch_first=True, padding_value=5).flip(1)
                batch = padded.to(self.device)
                initial_width = batch.size(1)
                padding_mask = batch == 5
                log_priors = torch.zeros(len(batch_rows), device=self.device)
                finished = torch.zeros(len(batch_rows), dtype=torch.bool, device=self.device)
                generated_columns = []
                previous_tokens = None
                with torch.no_grad():
                    logits, cache = prefill_causal(
                        self.model, batch, padding_mask, self.max_length - 1
                    )
                    for step in range(self.max_length - 1):
                        if step > 0:
                            logits = incremental_step(
                                self.model, cache, previous_tokens, initial_width + step - 1
                            )
                        next_tokens, selected_log_probs = self._sample(logits)
                        next_tokens = torch.where(
                            finished.unsqueeze(1),
                            torch.full_like(next_tokens, self.vocab["END_TOKEN"]),
                            next_tokens,
                        )
                        log_priors += selected_log_probs * (~finished).float()
                        finished |= next_tokens.squeeze(1) == self.vocab["END_TOKEN"]
                        generated_columns.append(next_tokens)
                        previous_tokens = next_tokens.squeeze(1)
                        if bool(finished.all()):
                            break
                    generated_batch = torch.cat(generated_columns, dim=1)
                for index, context in enumerate(batch_owners):
                    generated_tokens = generated_batch[index].detach().cpu().tolist()
                    candidate = self._decode(generated_tokens, context, float(log_priors[index]))
                    if candidate is not None:
                        output[context.key].append(candidate)
            return output

        for offset in range(0, len(rows), self.batch_size):
            batch_rows = rows[offset:offset + self.batch_size]
            batch_owners = owners[offset:offset + self.batch_size]
            sequences = [
                torch.cat([torch.tensor([2], dtype=torch.long), torch.tensor(row, dtype=torch.long)])
                for row in batch_rows
            ]
            reversed_sequences = [sequence.flip(0) for sequence in sequences]
            padded = pad_sequence(reversed_sequences, batch_first=True, padding_value=5).flip(1)
            batch = padded.to(self.device)
            initial_width = batch.size(1)
            padding_mask = batch == 5
            log_priors = torch.zeros(len(batch_rows), device=self.device)
            finished = torch.zeros(len(batch_rows), dtype=torch.bool, device=self.device)
            with torch.no_grad():
                for _ in range(self.max_length - 1):
                    logits = self.model(batch, src_key_padding_mask=padding_mask)[:, -1, :]
                    next_tokens, selected_log_probs = self._sample(logits)
                    next_tokens = torch.where(
                        finished.unsqueeze(1),
                        torch.full_like(next_tokens, self.vocab["END_TOKEN"]),
                        next_tokens,
                    )
                    log_priors += selected_log_probs * (~finished).float()
                    finished |= next_tokens.squeeze(1) == self.vocab["END_TOKEN"]
                    batch = torch.cat([batch, next_tokens], dim=1)
                    padding_mask = torch.cat([
                        padding_mask,
                        torch.zeros((len(batch_rows), 1), dtype=torch.bool, device=self.device),
                    ], dim=1)
                    if bool(finished.all()):
                        break
            for index, context in enumerate(batch_owners):
                generated_tokens = batch[index, initial_width:].detach().cpu().tolist()
                candidate = self._decode(
                    generated_tokens, context, float(log_priors[index])
                )
                if candidate is not None:
                    output[context.key].append(candidate)
        return output


class ZMapProber:
    """复用现有 ZMap 封装；目标文件生成不计入发送窗。"""

    def __init__(
        self, root: Path, local_ipv6: str, generated_folder: Path, zmap_folder: Path,
        interface: str, dns_domain: str, batch_rate: int, bgp_rate: float,
        as_rate: float, batch_targets: int,
    ) -> None:
        sys.path.insert(0, str(root.resolve()))
        from trap_det import trap

        self.trap = trap
        self.local_ipv6 = local_ipv6
        self.generated_folder = generated_folder
        self.zmap_folder = zmap_folder
        self.interface = interface
        self.dns_domain = dns_domain
        self.batch_rate = batch_rate
        self.bgp_rate = bgp_rate
        self.as_rate = as_rate
        self.batch_targets = batch_targets
        self.generated_folder.mkdir(parents=True, exist_ok=True)
        self.zmap_folder.mkdir(parents=True, exist_ok=True)
        if batch_rate and batch_targets:
            global_window = batch_targets / batch_rate
        else:
            global_window = 20.0
        self.window = max(global_window, 1 / bgp_rate, 1 / as_rate if as_rate else 0.0)
        self.global_quota = max(1, int(batch_rate * self.window)) if batch_rate else None
        self.bgp_quota = max(1, int(bgp_rate * self.window))
        self.as_quota = max(1, int(as_rate * self.window)) if as_rate else None
        self.last_submit: float | None = None

    def _chunks(
        self, candidates: list[Candidate], samples: dict[tuple[str, str], list[str]]
    ) -> Iterable[list[Candidate]]:
        grouped: dict[tuple[str, int], list[Candidate]] = {}
        for candidate in candidates:
            grouped.setdefault(scan_type(candidate.context.active_type), []).append(candidate)
        for group in grouped.values():
            chunk: list[Candidate] = []
            count = 0
            bgp_counts: Counter[str] = Counter()
            as_counts: Counter[str] = Counter()
            limits = [value for value in (self.batch_targets or None, self.global_quota) if value]
            batch_limit = min(limits) if limits else None
            for candidate in group:
                size = len(samples[candidate.key])
                bgp = str(candidate.context.bgp)
                asn = candidate.context.asnum
                exceeds = (
                    batch_limit is not None and count + size > batch_limit
                ) or bgp_counts[bgp] + size > self.bgp_quota or (
                    self.as_quota is not None and as_counts[asn] + size > self.as_quota
                )
                if chunk and exceeds:
                    yield chunk
                    chunk, count = [], 0
                    bgp_counts.clear()
                    as_counts.clear()
                chunk.append(candidate)
                count += size
                bgp_counts[bgp] += size
                as_counts[asn] += size
            if chunk:
                yield chunk

    def _scan_chunk(
        self, chunk: list[Candidate], samples: dict[tuple[str, str], list[str]]
    ) -> set[str]:
        records = []
        for index in range(max(len(samples[candidate.key]) for candidate in chunk)):
            for candidate in chunk:
                addresses = samples[candidate.key]
                if index < len(addresses):
                    records.append((candidate, addresses[index]))
        gen_file = tempfile.NamedTemporaryFile(
            mode="w", delete=False, dir=self.generated_folder, suffix=".txt"
        )
        result_file = tempfile.NamedTemporaryFile(
            delete=False, dir=self.zmap_folder, suffix=".txt"
        )
        result_file.close()
        try:
            with gen_file as target_file:
                for _, address in records:
                    target_file.write(address + "\n")
            if self.last_submit is not None:
                delay = self.window - (time.monotonic() - self.last_submit)
                if delay > 0:
                    time.sleep(delay)
            paced_rate = max(1, int(len(records) / self.window))
            protocol, port = scan_type(chunk[0].context.active_type)
            config = {
                "local_ipv6": self.local_ipv6,
                "generated_address_path": gen_file.name,
                "zmap_result_path": result_file.name,
                "protocol": protocol,
                "port": port,
                "interface": self.interface,
                "dns_domain": self.dns_domain,
                "rate": min(self.batch_rate, paced_rate) if self.batch_rate else paced_rate,
            }
            self.last_submit = time.monotonic()
            self.trap.startScaning(config)
            return self.trap.read_active_addresses(result_file.name)
        finally:
            for path in (gen_file.name, result_file.name):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass

    def probe_batch(
        self, candidates: Iterable[Candidate], threshold: float
    ) -> list[ProbeResult]:
        candidates = list(candidates)
        if not candidates:
            return []
        samples = {
            candidate.key: self.trap.prefix_to_sixteen(str(candidate.network))
            for candidate in candidates
        }
        results: dict[tuple[str, str], ProbeResult] = {}
        for chunk in self._chunks(candidates, samples):
            active = self._scan_chunk(chunk, samples)
            for candidate in chunk:
                addresses = samples[candidate.key]
                hits = sum(address in active for address in addresses)
                required = max(1, math.ceil(len(addresses) * threshold))
                results[candidate.key] = ProbeResult(
                    candidate, hits, len(addresses), threshold, hits >= required
                )
        return [results[candidate.key] for candidate in candidates]


class GranularityCorrector:
    """成功继续上移、失败回退减半；共享父网只探测一次。"""

    def __init__(self, prober: Prober, threshold: float) -> None:
        self.prober = prober
        self.threshold = threshold

    def correct_batch(self, observations: list[ProbeResult]) -> list[CorrectionResult]:
        states: dict[tuple[str, str], dict] = {}
        strict_check: dict[tuple[str, str], Candidate] = {}
        for observation in observations:
            candidate = observation.candidate
            required = max(1, math.ceil(observation.total * self.threshold))
            states[candidate.key] = {
                "candidate": candidate, "best_len": None,
                "lc": 0, "current_len": candidate.network.prefixlen,
                "outcomes": {}, "probes": 0, "steps": 0,
            }
            if observation.hits >= required:
                states[candidate.key]["best_len"] = candidate.network.prefixlen
                states[candidate.key]["outcomes"][candidate.network.prefixlen] = True
            else:
                strict_check[candidate.key] = candidate
        for result in self.prober.probe_batch(strict_check.values(), self.threshold):
            state = states[result.candidate.key]
            state["probes"] += result.probes
            state["steps"] += 1
            if result.suspected:
                state["best_len"] = result.candidate.network.prefixlen
                state["outcomes"][result.candidate.network.prefixlen] = True

        active = set()
        for key, state in states.items():
            if state["best_len"] is None:
                continue
            candidate = state["candidate"]
            delta = candidate.network.prefixlen - candidate.context.bgp.prefixlen
            if delta > 0:
                state["lc"] = delta
                state["current_len"] = candidate.context.bgp.prefixlen
                active.add(key)

        while active:
            pending: dict[tuple[str, str], Candidate] = {}
            owners: dict[tuple[str, str], list[tuple[str, str]]] = {}
            for key in sorted(active):
                state = states[key]
                length = state["current_len"]
                if length in state["outcomes"]:
                    continue
                candidate = state["candidate"]
                probe = Candidate(
                    candidate.context, prefix_at_length(candidate.network, length)
                )
                pending.setdefault(probe.key, probe)
                owners.setdefault(probe.key, []).append(key)
            results = self.prober.probe_batch(pending.values(), self.threshold)
            if len(results) != len(pending):
                raise RuntimeError("粒度矫正扫描结果数量不完整")
            for result in results:
                result_owners = owners[result.candidate.key]
                for index, key in enumerate(result_owners):
                    state = states[key]
                    state["outcomes"][result.candidate.network.prefixlen] = result.suspected
                    # 共享父网的实际探针只计给首个来源，其他分支复用观测。
                    state["probes"] += result.probes if index == 0 else 0
                    state["steps"] += 1

            next_active = set()
            for key in active:
                state = states[key]
                candidate = state["candidate"]
                length = state["current_len"]
                if length not in state["outcomes"]:
                    raise RuntimeError(f"缺少粒度矫正观测: {candidate.key} /{length}")
                if state["outcomes"][length]:
                    state["best_len"] = min(state["best_len"], length)
                    next_len = length - state["lc"]
                    if next_len < candidate.context.bgp.prefixlen:
                        continue
                    state["current_len"] = next_len
                else:
                    source_len = length + state["lc"]
                    state["lc"] //= 2
                    if state["lc"] < 1:
                        continue
                    next_len = source_len - state["lc"]
                    if not candidate.context.bgp.prefixlen <= next_len <= candidate.network.prefixlen:
                        raise RuntimeError(f"l_c 状态越界: {candidate.key} -> /{next_len}")
                    state["current_len"] = next_len
                next_active.add(key)
            active = next_active

        return [
            CorrectionResult(
                state["candidate"],
                prefix_at_length(state["candidate"].network, state["best_len"])
                if state["best_len"] is not None else None,
                state["probes"], state["steps"],
            )
            for state in states.values()
        ]


@dataclass
class ContextState:
    context: BGPContext
    generated: int = 0
    generation_attempts: int = 0
    idle_rounds: int = 0
    done_reason: str | None = None
    attempted: set[str] = field(default_factory=set)
    candidate_order: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PipelineConfig:
    generate_per_bgp: int = 1
    per_bgp_budget: int = 20
    max_rounds: int = 20
    max_generation_attempts: int = 16
    max_idle_rounds: int = 3
    candidate_threshold: float = 0.75
    correction_threshold: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "generate_per_bgp", "per_bgp_budget", "max_rounds",
            "max_generation_attempts", "max_idle_rounds",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须为正整数")
        for name in ("candidate_threshold", "correction_threshold"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} 必须在 (0, 1] 内")


class FeedbackPipeline:
    def __init__(
        self, contexts: Iterable[BGPContext], generator: Generator, prober: Prober,
        config: PipelineConfig, output_dir: Path,
    ) -> None:
        self.states = {context.key: ContextState(context) for context in contexts}
        self.generator = generator
        self.prober = prober
        self.config = config
        self.corrector = GranularityCorrector(prober, config.correction_threshold)
        self.feedback = FeedbackIndex()
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.totals: Counter[str] = Counter()

    def _generate(self, active: list[ContextState]) -> list[Candidate]:
        remaining = {
            state.context.key: min(
                self.config.generate_per_bgp,
                self.config.per_bgp_budget - state.generated,
            )
            for state in active
        }
        accepted: list[Candidate] = []
        for _ in range(self.config.max_generation_attempts):
            remaining = {key: value for key, value in remaining.items() if value > 0}
            if not remaining:
                break
            contexts = [self.states[key].context for key in remaining]
            generated = self.generator.generate(contexts, 1)
            for key, need in list(remaining.items()):
                state = self.states[key]
                raw = generated.get(key, [])
                self.totals["raw_generated"] += len(raw)
                for candidate in raw:
                    if candidate.context.key != key or not candidate.network.subnet_of(state.context.bgp):
                        self.totals["invalid_candidates"] += 1
                        continue
                    if self.feedback.contains(state.context, candidate.network):
                        self.totals["suppression_hits"] += 1
                        continue
                    if str(candidate.network) in state.attempted:
                        self.totals["duplicate_candidates"] += 1
                        continue
                    state.attempted.add(str(candidate.network))
                    state.generated += 1
                    accepted.append(candidate)
                    need -= 1
                    if need == 0:
                        break
                remaining[key] = need
        return accepted

    def _round(
        self, round_number: int, active: list[ContextState], stats_file
    ) -> None:
        started = time.monotonic()
        before = self.totals.copy()
        generated_before = {state.context.key: state.generated for state in active}
        candidates = self._generate(active)
        probe_results = self.prober.probe_batch(candidates, self.config.candidate_threshold)
        suspected = [result for result in probe_results if result.suspected]
        for result in probe_results:
            self.totals["candidate_probe_packets"] += result.probes
            if not result.suspected:
                self.feedback.record_negative(
                    result.candidate, result.hits, result.total, "candidate_below_threshold"
                )
        corrections = self.corrector.correct_batch(suspected)
        new_confirmed = 0
        for result in corrections:
            self.totals["correction_probe_packets"] += result.probes
            self.totals["correction_steps"] += result.steps
            if result.confirmed is None:
                self.feedback.record_negative(
                    result.original, 0, 0, "correction_failed"
                )
            elif self.feedback.add(result.original.context, result.confirmed):
                new_confirmed += 1
        remaining, fully_covered, per_context = self.feedback.remaining_space(
            state.context for state in self.states.values()
        )
        for state in active:
            if per_context[state.context.key] == 0:
                state.done_reason = "confirmed_space_covered"
            elif state.generated >= self.config.per_bgp_budget:
                state.done_reason = "candidate_budget_exhausted"
            produced = state.generated > generated_before[state.context.key]
            if produced:
                state.idle_rounds = 0
            elif not state.done_reason:
                state.idle_rounds += 1
            if state.idle_rounds >= self.config.max_idle_rounds and not state.done_reason:
                state.done_reason = "generation_exhausted"
        self.totals["generated"] += len(candidates)
        self.totals["probed_candidates"] += len(probe_results)
        self.totals["suspected"] += len(suspected)
        self.totals["corrected"] += len(corrections)
        self.totals["negative_candidates"] += sum(
            not result.suspected for result in probe_results
        ) + sum(result.confirmed is None for result in corrections)
        self.totals["new_confirmed_frps"] += new_confirmed
        delta = self.totals - before
        record = {
            "round": round_number,
            "active_bgp": len(active),
            "raw_generated": delta["raw_generated"],
            "generated": len(candidates),
            "probed": len(probe_results),
            "probe_packets": delta["candidate_probe_packets"] + delta["correction_probe_packets"],
            "corrected": len(corrections),
            "new_confirmed_frps": new_confirmed,
            "suppression_hits": delta["suppression_hits"],
            "duplicate_candidates": delta["duplicate_candidates"],
            "invalid_candidates": delta["invalid_candidates"],
            "negative_candidates": delta["negative_candidates"],
            "remaining_space_est": remaining,
            "fully_suppressed_bgp": fully_covered,
            "remaining_candidate_budget": sum(
                self.config.per_bgp_budget - state.generated
                for state in self.states.values()
            ),
            "elapsed_seconds": round(time.monotonic() - started, 6),
            "totals": dict(self.totals),
        }
        stats_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        stats_file.flush()
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def run(self) -> dict:
        with (self.output_dir / "round_stats.jsonl").open("w", encoding="utf-8") as stats_file:
            for round_number in range(1, self.config.max_rounds + 1):
                active = [state for state in self.states.values() if state.done_reason is None]
                if not active:
                    break
                self._round(round_number, active, stats_file)
        for state in self.states.values():
            if state.done_reason is None:
                state.done_reason = "max_rounds_reached"
        return self._write_outputs()

    def _write_outputs(self) -> dict:
        records = []
        for state in self.states.values():
            for network in self.feedback.networks(state.context):
                records.append((state.context, network))
        final = sorted({str(network) for _, network in records})
        atomic_write(self.output_dir / "final.txt", "".join(line + "\n" for line in final))
        csv_buffer = tempfile.NamedTemporaryFile(
            mode="w", delete=False, dir=self.output_dir, suffix=".csv", encoding="utf-8", newline=""
        )
        try:
            with csv_buffer as output:
                writer = csv.writer(output)
                writer.writerow(["active_type", "asnum", "bgp_prefix", "confirmed_frp"])
                for context, network in sorted(
                    records, key=lambda item: (item[0].active_type, item[0].asnum, str(item[1]))
                ):
                    writer.writerow([context.active_type, context.asnum, context.bgp, network])
            os.replace(csv_buffer.name, self.output_dir / "confirmed_frp.csv")
        except Exception:
            os.unlink(csv_buffer.name)
            raise
        remaining, fully_covered, _ = self.feedback.remaining_space(
            state.context for state in self.states.values()
        )
        summary = {
            "complete": True,
            "contexts": len(self.states),
            "confirmed_frps": len(records),
            "unique_output_prefixes": len(final),
            "remaining_space_est": remaining,
            "remaining_space_definition": "1 - union(confirmed FRP space) / union(input BGP space)",
            "fully_suppressed_bgp": fully_covered,
            "candidate_threshold": self.config.candidate_threshold,
            "correction_threshold": self.config.correction_threshold,
            "totals": dict(self.totals),
            "states": [
                {
                    "context": state.context.key,
                    "generated": state.generated,
                    "done_reason": state.done_reason,
                    "attempted": len(state.attempted),
                }
                for state in self.states.values()
            ],
        }
        atomic_write(
            self.output_dir / "summary.json",
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        )
        return summary


def atomic_write(path: Path, content: str) -> None:
    temporary = tempfile.NamedTemporaryFile(
        mode="w", delete=False, dir=path.parent, encoding="utf-8"
    )
    try:
        with temporary as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary.name, path)
    except Exception:
        try:
            os.unlink(temporary.name)
        except FileNotFoundError:
            pass
        raise


def read_contexts(path: Path) -> list[BGPContext]:
    contexts = []
    with path.open(newline="", encoding="utf-8") as source:
        for line_number, row in enumerate(csv.reader(source), 1):
            if not row or not any(cell.strip() for cell in row):
                continue
            if line_number == 1 and (
                row[0].strip().lower() in {"as", "asn", "asnum"}
                or "bgp" in row[min(4, len(row) - 1)].lower()
            ):
                continue
            if len(row) != 6:
                raise ValueError(f"{path}:{line_number} 应为六列，实际为 {len(row)} 列")
            asnum, org, category, subcategory, prefix, active_type = map(str.strip, row)
            if "/" in prefix:
                bgp = canonical_network(prefix)
            else:
                if any(bit not in "01" for bit in prefix) or len(prefix) > 128:
                    raise ValueError(f"{path}:{line_number} 非法 BGP 二进制前缀")
                length = len(prefix)
                value = int(prefix or "0", 2) << (128 - length)
                bgp = IPv6Network((value, length))
            scan_type(active_type)
            contexts.append(BGPContext(asnum, org, category, subcategory, bgp, active_type))
    if not contexts:
        raise ValueError(f"输入文件没有 BGP 上下文: {path}")
    unique = {context.key: context for context in contexts}
    return list(unique.values())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="六列 BGP 上下文 CSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gungnir-root", type=Path, default=Path(__file__).resolve().parent / "Gungnir")
    parser.add_argument("--local-ipv6", required=True)
    parser.add_argument("--interface", default="eth0")
    parser.add_argument("--dns-domain", default="example.com")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--generator-batch-size", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.6)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generate-per-bgp", type=int, default=1)
    parser.add_argument("--per-bgp-budget", type=int, default=20)
    parser.add_argument("--max-rounds", type=int, default=20)
    parser.add_argument("--max-generation-attempts", type=int, default=16)
    parser.add_argument("--max-idle-rounds", type=int, default=3)
    parser.add_argument("--candidate-threshold", type=float, default=0.75)
    parser.add_argument("--correction-threshold", type=float, default=1.0)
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
    PipelineConfig(
        args.generate_per_bgp, args.per_bgp_budget, args.max_rounds,
        args.max_generation_attempts, args.max_idle_rounds,
        args.candidate_threshold, args.correction_threshold,
    )
    return args


def main() -> None:
    args = parse_args()
    root = args.gungnir_root.resolve()
    contexts = read_contexts(args.input)
    work_dir = args.output_dir / args.run_id
    work_dir.mkdir(parents=True, exist_ok=False)
    generator = GungnirModelGenerator(
        root=root,
        model_path=args.model_path or root / "model/Gungnir.pth",
        dataset=args.dataset or root / "data/Population_Gungnir_sample.csv",
        device_name=args.device,
        batch_size=args.generator_batch_size,
        max_length=args.max_length,
        top_p=args.top_p,
        temperature=args.temperature,
        seed=args.seed,
    )
    prober = ZMapProber(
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
    )
    config = PipelineConfig(
        generate_per_bgp=args.generate_per_bgp,
        per_bgp_budget=args.per_bgp_budget,
        max_rounds=args.max_rounds,
        max_generation_attempts=args.max_generation_attempts,
        max_idle_rounds=args.max_idle_rounds,
        candidate_threshold=args.candidate_threshold,
        correction_threshold=args.correction_threshold,
    )
    pipeline = FeedbackPipeline(contexts, generator, prober, config, work_dir)
    summary = pipeline.run()
    print(json.dumps({"work_dir": str(work_dir), "summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
