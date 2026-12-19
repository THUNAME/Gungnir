#!/usr/bin/env python3
"""Budgeted MAPD baseline over BGP routing prefixes.

For each target BGP routing prefix, a budget B is the number of random /64
subprefix candidates sampled under that prefix. A shared ordered pool of
MAX_BUDGET (default 50) unique /64 children is drawn deterministically for each
prefix; budget B keeps the first B candidates, so budget 10 is a subset of
budget 30 and budget 50.

Each sampled /64 candidate is independently verified by probing 16 addresses,
one in each of its 16 4-bit subprefixes [0-f], and is marked as an aliased
(fully responsive) prefix only when all 16 probes receive responses (16/16 by
default). Probing the first max(budgets) candidates per prefix once yields the
hit sets for all requested budgets without duplicate probing.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

MAPD_DIR = Path(__file__).resolve().parent.parent
if str(MAPD_DIR) not in sys.path:
    sys.path.insert(0, str(MAPD_DIR))

from mapd import ZMapProbeBackend, load_prefixes, nibble_sample_addresses  # noqa: E402


def parse_budgets(value: str) -> tuple[int, ...]:
    budgets = tuple(sorted({int(token) for token in value.split(",") if token.strip()}))
    if not budgets or any(b <= 0 for b in budgets):
        raise ValueError(f"invalid budgets: {value!r}")
    return budgets


def _seed_rng(key: str, seed: int) -> random.Random:
    digest = hashlib.blake2b(f"{seed}|{key}".encode("utf-8"), digest_size=16).digest()
    return random.Random(int.from_bytes(digest, "big"))


def sample_ordered_children(
    prefix: ipaddress.IPv6Network, seed: int, max_budget: int
) -> list[int]:
    """Ordered list of up to max_budget unique /64 child network addresses."""
    if prefix.prefixlen > 64:
        return []
    base = int(prefix.network_address)
    if prefix.prefixlen == 64:
        return [base]
    total_children = 1 << (64 - prefix.prefixlen)
    count = min(max_budget, total_children)
    indices = _seed_rng(str(prefix), seed).sample(range(total_children), count)
    return [base + (index << 64) for index in indices]


def candidate_probe_addresses(candidate: str, seed: int) -> tuple[str, ...]:
    """16 addresses, one random address per 0-f 4-bit subprefix of a /64."""
    return nibble_sample_addresses(candidate, _seed_rng(candidate + "|probe", seed))


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(tmp, path)


def prefix_is_aliased(
    candidate_addresses: list[tuple[str, ...]], active: set[str], required: int
) -> int:
    return sum(sum(1 for address in addresses if address in active) for addresses in candidate_addresses)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefixes", type=Path, default=Path("data/target_bgp_prefixes.txt"))
    parser.add_argument("--protocol", choices=("icmp", "tcp", "udp"), default="icmp")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--dns-domain", default="example.com")
    parser.add_argument("--name", default=None, help="combo name for output/state (default derived from protocol/port)")
    parser.add_argument("--budgets", default="10,30")
    parser.add_argument("--max-budget", type=int, default=50)
    parser.add_argument("--parents-per-batch", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--response-threshold", type=float, default=1.0)
    parser.add_argument("--rate-pps", type=int, default=5000)
    parser.add_argument("--interface", default=os.environ.get("GUNGNIR_INTERFACE"))
    parser.add_argument("--local-ipv6", default=os.environ.get("GUNGNIR_LOCAL_IPV6"))
    parser.add_argument("--gateway-mac", default=os.environ.get("GUNGNIR_GATEWAY_MAC"))
    parser.add_argument("--zmap-path", default=os.environ.get("GUNGNIR_ZMAP_PATH"))
    parser.add_argument("--use-sudo", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--state-dir", type=Path, default=Path("MAPD/work/budget64"))
    parser.add_argument("--output-dir", type=Path, default=Path("MAPD/results"))
    parser.add_argument("--limit-parents", type=int, default=None)
    args = parser.parse_args()

    if not args.interface or not args.local_ipv6:
        parser.error("--interface and --local-ipv6 (or GUNGNIR_* env vars) are required")
    if not args.zmap_path:
        parser.error("--zmap-path (or GUNGNIR_ZMAP_PATH) is required")
    budgets = parse_budgets(args.budgets)
    if max(budgets) > args.max_budget:
        parser.error("--max-budget must be >= every budget")
    if not 0.0 < args.response_threshold <= 1.0:
        parser.error("--response-threshold must be in (0, 1]")
    if args.parents_per_batch < 1:
        parser.error("--parents-per-batch must be positive")
    probe_limit = max(budgets)
    name = args.name or ("icmpv6" if args.protocol == "icmp" else f"{args.protocol}{args.port}")

    prefixes = load_prefixes(args.prefixes)
    if args.limit_parents is not None:
        prefixes = prefixes[: args.limit_parents]
    batches = [prefixes[i : i + args.parents_per_batch] for i in range(0, len(prefixes), args.parents_per_batch)]

    # Prefix length summary / theoretical candidate counts.
    skipped_gt64 = sum(1 for p in prefixes if ipaddress.ip_network(p, strict=False).prefixlen > 64)
    candidates_drawn = {budget: 0 for budget in budgets}
    for prefix_str in prefixes:
        prefixlen = ipaddress.ip_network(prefix_str, strict=False).prefixlen
        if prefixlen > 64:
            continue
        if prefixlen == 64:
            for budget in budgets:
                candidates_drawn[budget] += 1
        else:
            total_children = 1 << (64 - prefixlen)
            for budget in budgets:
                candidates_drawn[budget] += min(budget, total_children)

    combo_state = args.state_dir / name
    combo_state.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "name": name,
        "prefixes": str(args.prefixes),
        "prefix_count": len(prefixes),
        "protocol": args.protocol,
        "port": args.port,
        "dns_domain": args.dns_domain if args.protocol == "udp" else None,
        "budgets": list(budgets),
        "probe_limit": probe_limit,
        "max_budget": args.max_budget,
        "seed": args.seed,
        "parents_per_batch": args.parents_per_batch,
        "batch_count": len(batches),
        "response_threshold": args.response_threshold,
    }
    meta_path = combo_state / "run_meta.json"
    if meta_path.exists():
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if old_meta != run_meta:
            raise SystemExit(
                "state metadata mismatch; use a different --state-dir or remove the old state:\n"
                f"existing={json.dumps(old_meta, sort_keys=True)}\n"
                f"current ={json.dumps(run_meta, sort_keys=True)}"
            )
    else:
        atomic_write_json(meta_path, run_meta)

    required = max(1, math.ceil(16 * args.response_threshold))
    backend = ZMapProbeBackend(
        interface=args.interface,
        local_ipv6=args.local_ipv6,
        protocol=args.protocol,
        port=args.port,
        dns_domain=args.dns_domain,
        rate_pps=args.rate_pps,
        zmap_path=args.zmap_path,
        gateway_mac=args.gateway_mac,
        use_sudo=args.use_sudo,
    )

    print(
        f"[{name}] prefixes={len(prefixes)} batches={len(batches)} "
        f"budgets={list(budgets)} probe_limit={probe_limit} "
        f"parents_per_batch={args.parents_per_batch} rate_pps={args.rate_pps}",
        flush=True,
    )

    t_all = time.time()
    completed = 0
    for batch_idx, batch_prefixes in enumerate(batches):
        done_path = combo_state / f"batch_{batch_idx:04d}.done.json"
        tsv_path = combo_state / f"batch_{batch_idx:04d}.tsv"
        if done_path.exists():
            completed += 1
            continue

        t0 = time.time()
        cand_owners: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for parent in batch_prefixes:
            network = ipaddress.ip_network(parent, strict=False)
            children = sample_ordered_children(network, args.seed, args.max_budget)
            for rank, child_int in enumerate(children[:probe_limit]):
                candidate = f"{ipaddress.IPv6Address(child_int)}/64"
                cand_owners[candidate].append((parent, rank))

        candidates = list(cand_owners)
        candidate_addresses: list[tuple[str, ...]] = []
        address_owners: dict[str, list[int]] = defaultdict(list)
        for candidate_idx, candidate in enumerate(candidates):
            addresses = candidate_probe_addresses(candidate, args.seed)
            candidate_addresses.append(addresses)
            for address in addresses:
                address_owners[address].append(candidate_idx)
        unique_addresses = sorted(address_owners)
        active = backend.probe(unique_addresses) if unique_addresses else set()

        aliased_rows: list[str] = []
        aliased_occurrences = 0
        for candidate_idx, candidate in enumerate(candidates):
            addresses = candidate_addresses[candidate_idx]
            responsive = sum(1 for address in addresses if address in active)
            if responsive < required:
                continue
            for parent, rank in cand_owners[candidate]:
                aliased_rows.append(f"{parent}\t{rank}\t{candidate}\t{responsive}\n")
                aliased_occurrences += 1

        tmp_tsv = tsv_path.with_name(tsv_path.name + ".tmp")
        with tmp_tsv.open("w", encoding="utf-8") as out:
            out.writelines(aliased_rows)
        os.replace(tmp_tsv, tsv_path)

        elapsed = time.time() - t0
        done_payload = {
            "batch_index": batch_idx,
            "parent_count": len(batch_prefixes),
            "candidate_occurrences": sum(len(v) for v in cand_owners.values()),
            "unique_candidates": len(candidates),
            "unique_addresses": len(unique_addresses),
            "aliased_occurrences": aliased_occurrences,
            "elapsed_seconds": elapsed,
        }
        atomic_write_json(done_path, done_payload)
        completed += 1
        print(
            f"[{name}] batch {batch_idx + 1}/{len(batches)} "
            f"candidates={len(candidates)} addresses={len(unique_addresses)} "
            f"aliased_occ={aliased_occurrences} elapsed={elapsed:.1f}s",
            flush=True,
        )

    # Aggregate aliased occurrences across all completed batches into nested budgets.
    hit_by_budget: dict[int, set[str]] = {budget: set() for budget in budgets}
    parents_by_budget: dict[int, set[str]] = {budget: set() for budget in budgets}
    total_unique_candidates = 0
    total_unique_addresses = 0
    total_scan_seconds = 0.0
    for batch_idx in range(len(batches)):
        done_path = combo_state / f"batch_{batch_idx:04d}.done.json"
        if not done_path.exists():
            raise SystemExit(f"missing completed batch: {done_path}")
        meta = json.loads(done_path.read_text(encoding="utf-8"))
        total_unique_candidates += int(meta["unique_candidates"])
        total_unique_addresses += int(meta["unique_addresses"])
        total_scan_seconds += float(meta["elapsed_seconds"])
        tsv_path = combo_state / f"batch_{batch_idx:04d}.tsv"
        if tsv_path.exists():
            with tsv_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    parent, rank_str, candidate = parts[0], parts[1], parts[2]
                    rank = int(rank_str)
                    for budget in budgets:
                        if rank < budget:
                            hit_by_budget[budget].add(candidate)
                            parents_by_budget[budget].add(parent)

    protocol_summary: dict[str, object] = {
        "protocol": args.protocol,
        "port": args.port,
        "candidate_prefixes": len(prefixes),
        "skipped_prefixes_longer_than_64": skipped_gt64,
        "response_threshold": args.response_threshold,
        "required_responses_per_candidate": required,
        "max_budget": args.max_budget,
        "probed_rank_limit": probe_limit,
        "seed": args.seed,
        "parents_per_batch": args.parents_per_batch,
        "batches": len(batches),
        "unique_candidates_probed": total_unique_candidates,
        "unique_addresses_probed": total_unique_addresses,
        "elapsed_scan_seconds": round(total_scan_seconds, 1),
        "budgets": {},
    }

    for budget in budgets:
        out_dir = args.output_dir / f"budget{budget}"
        out_path = out_dir / f"mapd_{name}_aliased.txt"
        ordered = sorted(
            hit_by_budget[budget],
            key=lambda value: int(ipaddress.IPv6Address(value.split("/")[0])),
        )
        atomic_write_lines(out_path, ordered)
        protocol_summary["budgets"][str(budget)] = {
            "candidates_drawn": candidates_drawn[budget],
            "hit_prefixes": len(ordered),
            "hit_target_prefixes": len(parents_by_budget[budget]),
            "output_file": str(out_path),
        }
        print(
            f"[{name}] budget{budget}: hit /64 prefixes={len(ordered)} "
            f"hit target prefixes={len(parents_by_budget[budget])} -> {out_path}",
            flush=True,
        )

    summary_path = args.output_dir / "budget_sampling_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {}
    summary.update(
        {
            "method": (
                "Budgeted MAPD over BGP prefixes: per prefix sample up to max_budget "
                "ordered random /64 candidates (budget b = first b); each candidate is "
                "verified by 16 addresses (one per 0-f subprefix) and marked FRP at 16/16"
            ),
            "input_prefixes": str(args.prefixes),
            "candidate_prefixes": len(prefixes),
            "max_budget": args.max_budget,
            "budgets": list(budgets),
            "seed": args.seed,
            "sampling_order": (
                "per-prefix blake2b(seed|prefix) RNG; nested budgets "
                "budget10 subset budget30 subset budget50; probe addresses use "
                "per-candidate blake2b(seed|candidate|probe) RNG, identical across protocols"
            ),
        }
    )
    summary.setdefault("protocols", {})[name] = protocol_summary
    atomic_write_json(summary_path, summary)

    print(
        f"[{name}] done: batches={completed}/{len(batches)} "
        f"unique_candidates={total_unique_candidates} "
        f"unique_addresses={total_unique_addresses} "
        f"wall={time.time() - t_all:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
