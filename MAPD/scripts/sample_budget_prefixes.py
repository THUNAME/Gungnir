#!/usr/bin/env python3
"""Nested per-prefix /64 candidate sampling for MAPD probing budgets.

For every BGP prefix in the input list, draw an ordered pseudo-random list of
up to --max-budget /64 child prefixes. Budget b uses the first b draws of each
prefix, so budget 10 is a subset of budget 30 and budget 50 (nested sampling).
A sampled /64 prefix is marked as a hit when it is contained in one of the
aliased prefixes from the previous MAPD results
(results/mapd_<protocol>_aliased.txt).

Samples for the same BGP prefix use the same per-prefix RNG stream across all
protocols, so hit sets across protocols are directly comparable.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import ipaddress
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

DEFAULT_PROTOCOLS = ("icmpv6", "tcp80", "tcp22", "tcp443", "udp53")


def parse_budgets(value: str) -> tuple[int, ...]:
    budgets = tuple(sorted({int(token) for token in value.split(",") if token.strip()}))
    if not budgets or any(b <= 0 for b in budgets):
        raise ValueError(f"invalid budgets: {value!r}")
    return budgets


def build_hit_intervals(path: Path) -> tuple[list[int], list[int]]:
    """Merge hit prefixes (prefix length <= 64) into disjoint address intervals."""
    intervals: list[tuple[int, int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            value = line.strip()
            if not value:
                continue
            network = ipaddress.ip_network(value, strict=False)
            if network.prefixlen > 64:
                # A /64 candidate cannot be contained in a longer prefix.
                continue
            start = int(network.network_address)
            end = start + (1 << (128 - network.prefixlen)) - 1
            intervals.append((start, end))
    intervals.sort()
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1] + 1:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return [start for start, _ in merged], [end for _, end in merged]


def contains(starts: list[int], ends: list[int], value: int) -> bool:
    idx = bisect.bisect_right(starts, value) - 1
    return idx >= 0 and value <= ends[idx]


def overlaps(starts: list[int], ends: list[int], start: int, end: int) -> bool:
    idx = bisect.bisect_left(ends, start)
    return idx < len(starts) and starts[idx] <= end


def fully_contained(starts: list[int], ends: list[int], start: int, end: int) -> bool:
    idx = bisect.bisect_right(starts, start) - 1
    return idx >= 0 and start >= starts[idx] and end <= ends[idx]


def prefix_rng(prefix: str, seed: int) -> random.Random:
    digest = hashlib.blake2b(f"{seed}|{prefix}".encode("utf-8"), digest_size=16).digest()
    return random.Random(int.from_bytes(digest, "big"))


def sample_child_networks(prefix: ipaddress.IPv6Network, seed: int, max_budget: int) -> list[int]:
    """Ordered pseudo-random /64 child network addresses (same order for all protocols)."""
    prefixlen = prefix.prefixlen
    base = int(prefix.network_address)
    if prefixlen > 64:
        return []
    if prefixlen == 64:
        return [base]
    total_children = 1 << (64 - prefixlen)
    count = min(max_budget, total_children)
    indices = prefix_rng(str(prefix), seed).sample(range(total_children), count)
    return [base + (index << 64) for index in indices]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefixes", type=Path, default=Path("data/target_bgp_prefixes.txt"))
    parser.add_argument("--results-dir", type=Path, default=Path("MAPD/results"))
    parser.add_argument("--output-dir", type=Path, default=Path("MAPD/results"))
    parser.add_argument("--budgets", default="10,30")
    parser.add_argument("--max-budget", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--protocols", default=",".join(DEFAULT_PROTOCOLS))
    args = parser.parse_args()

    budgets = parse_budgets(args.budgets)
    if max(budgets) > args.max_budget:
        parser.error("--max-budget must be >= every budget")
    protocols = [item.strip() for item in args.protocols.split(",") if item.strip()]

    intervals: dict[str, tuple[list[int], list[int]]] = {}
    for name in protocols:
        hit_file = args.results_dir / f"mapd_{name}_aliased.txt"
        if not hit_file.exists():
            parser.error(f"missing aliased results for {name}: {hit_file}")
        intervals[name] = build_hit_intervals(hit_file)

    hit_networks: dict[tuple[str, int], set[int]] = {
        (name, budget): set() for name in protocols for budget in budgets
    }
    hit_parents: dict[tuple[str, int], set[str]] = {
        (name, budget): set() for name in protocols for budget in budgets
    }
    total_candidates = {budget: 0 for budget in budgets}
    prefix_count = 0
    skipped_gt64 = 0

    with args.prefixes.open("r", encoding="utf-8") as handle:
        for line in handle:
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            prefix = ipaddress.ip_network(value, strict=False)
            prefix_key = str(prefix)
            prefix_count += 1
            if prefix.prefixlen > 64:
                skipped_gt64 += 1
                continue

            children = sample_child_networks(prefix, args.seed, args.max_budget)
            for budget in budgets:
                total_candidates[budget] += min(budget, len(children))

            prefix_start = int(prefix.network_address)
            prefix_end = int(prefix.broadcast_address)
            for name in protocols:
                starts, ends = intervals[name]
                if not overlaps(starts, ends, prefix_start, prefix_end):
                    continue
                if fully_contained(starts, ends, prefix_start, prefix_end):
                    for budget in budgets:
                        take = children[:budget]
                        if take:
                            hit_networks[(name, budget)].update(take)
                            hit_parents[(name, budget)].add(prefix_key)
                    continue
                for child_index, child in enumerate(children):
                    if not contains(starts, ends, child):
                        continue
                    for budget in budgets:
                        if child_index < budget:
                            hit_networks[(name, budget)].add(child)
                            hit_parents[(name, budget)].add(prefix_key)

    summary: dict[str, object] = {
        "method": "MAPD nested /64 candidate sampling derived from 50-sample pool",
        "hit_criterion": "sampled /64 is contained in a previous MAPD aliased prefix (mapd_<protocol>_aliased.txt)",
        "input_prefixes": str(args.prefixes),
        "candidate_prefixes": prefix_count,
        "skipped_prefixes_longer_than_64": skipped_gt64,
        "max_budget": args.max_budget,
        "budgets": list(budgets),
        "seed": args.seed,
        "sampling_order": "per-prefix blake2b(seed|prefix) seeded RNG; budget b = first b of 50 draws",
        "protocols": {},
    }

    protocol_summary: dict[str, dict[str, object]] = {}
    for name in protocols:
        protocol_summary[name] = {}
        for budget in budgets:
            networks = sorted(hit_networks[(name, budget)])
            output_dir = args.output_dir / f"budget{budget}"
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"mapd_{name}_aliased.txt"
            with output_path.open("w", encoding="utf-8") as out:
                for network in networks:
                    out.write(f"{ipaddress.IPv6Address(network)}/64\n")
            protocol_summary[name][str(budget)] = {
                "candidates_drawn": total_candidates[budget],
                "hit_prefixes": len(networks),
                "hit_target_prefixes": len(hit_parents[(name, budget)]),
                "output_file": str(output_path),
            }
        print(f"{name}: " + ", ".join(
            f"budget{b}={protocol_summary[name][str(b)]['hit_prefixes']} hit /64"
            for b in budgets
        ), flush=True)
    summary["protocols"] = protocol_summary

    summary_path = args.output_dir / "budget_sampling_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"summary written: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
