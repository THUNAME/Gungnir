"""Multi-Level Aliased Prefix Detection (MAPD) baseline for IPv6 FRP probing.

Reference:
    O. Gasser et al., "Clusters in the Expanse: Understanding and Unbiasing
    IPv6 Hitlists", ACM IMC 2018, Section 5.1.

Canonical MAPD probes one pseudo-random address in each of the 16 4-bit
subprefixes ``[0-f]`` of a candidate prefix and marks the prefix as aliased
(fully responsive) only when all 16 probes receive responses. Prefixes with
fewer than 16 addresses are enumerated completely. Two candidate generation
modes are supported:

* ``prefix``: treat each input prefix (e.g. a BGP-announced prefix) as a
  candidate, matching the paper's BGP-based probing mode.
* ``hitlist``: map each input address to all containing /64../124 prefixes in
  4-bit steps, keep prefixes with at least ``--min-targets`` targets (/64 is
  exempt), probe each candidate, and optionally filter aliased addresses by
  longest-prefix match.

The probing backend reuses ``zmapv6_runtime.make_zmapv6_scanner`` so MAPD
follows the same ZMapv6 protocol/port conventions as Gungnir's online scanner.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import os
import random
import secrets
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

try:
    from zmapv6_runtime import DEFAULT_ZMAP, make_zmapv6_scanner
except ImportError:
    from .zmapv6_runtime import DEFAULT_ZMAP, make_zmapv6_scanner


DEFAULT_HITLIST_PREFIX_LENGTHS = tuple(range(64, 125, 4))
DEFAULT_MIN_TARGETS = 100
DEFAULT_RESPONSE_THRESHOLD = 1.0
DEFAULT_BATCH_SIZE = 1000
DEFAULT_RATE_PPS = 5000


@dataclass(frozen=True)
class MapdCandidate:
    """A candidate prefix to be tested with MAPD's 0-f fan-out."""

    prefix: str
    level: int
    target_count: int = 0


class ProbeBackend(Protocol):
    """Minimal probing interface used by :func:`evaluate_candidates`."""

    def probe(self, addresses: Sequence[str]) -> set[str]:
        """Return the subset of addresses that responded to probes."""


class ZMapProbeBackend:
    """Probe addresses through the existing ZMapv6 runtime wrapper."""

    def __init__(
        self,
        *,
        interface: str,
        local_ipv6: str,
        protocol: str = "icmp",
        port: int = 0,
        dns_domain: str = "example.com",
        rate_pps: int = DEFAULT_RATE_PPS,
        zmap_path: str | None = None,
        gateway_mac: str | None = None,
        use_sudo: bool = True,
    ):
        if not interface:
            raise ValueError("interface is required for ZMapv6 probing")
        if not local_ipv6:
            raise ValueError("local_ipv6 is required for ZMapv6 probing")
        if protocol not in {"icmp", "tcp", "udp"}:
            raise ValueError(f"unsupported probe protocol: {protocol}")
        if rate_pps <= 0:
            raise ValueError("rate_pps must be positive")

        if not port:
            if protocol == "tcp":
                port = 80
            elif protocol == "udp":
                port = 53
        self.interface = interface
        self.local_ipv6 = local_ipv6
        self.protocol = protocol
        self.port = int(port)
        self.dns_domain = dns_domain
        self.rate_pps = int(rate_pps)
        self._scanner = make_zmapv6_scanner(
            interface=interface,
            zmap_path=str(zmap_path or os.environ.get("GUNGNIR_ZMAP_PATH") or DEFAULT_ZMAP),
            gateway_mac=gateway_mac,
            rate_pps=self.rate_pps,
            protocol=protocol,
            port=self.port,
            dns_domain=dns_domain,
            use_sudo=use_sudo,
        )

    def probe(self, addresses: Sequence[str]) -> set[str]:
        unique_addresses = sorted(set(addresses))
        if not unique_addresses:
            return set()

        with tempfile.TemporaryDirectory(prefix="mapd_") as temporary_directory:
            directory = Path(temporary_directory)
            target_path = directory / "targets.txt"
            result_path = directory / "result.csv"
            target_path.write_text(
                "".join(address + "\n" for address in unique_addresses),
                encoding="utf-8",
            )
            scan_config = {
                "generated_address_path": str(target_path),
                "zmap_result_path": str(result_path),
                "local_ipv6": self.local_ipv6,
                "rate_pps": self.rate_pps,
            }
            self._scanner(scan_config)
            if not result_path.exists():
                raise RuntimeError(f"ZMapv6 result file not found: {result_path}")
            return _read_active_addresses(result_path)


def _read_active_addresses(path: Path) -> set[str]:
    active: set[str] = set()
    with path.open("r", encoding="utf-8") as result_file:
        for line_number, line in enumerate(result_file, 1):
            value = line.strip().split(",", 1)[0].strip()
            if not value or value == "saddr":
                continue
            try:
                active.add(str(ipaddress.IPv6Address(value)))
            except ValueError as exc:
                raise RuntimeError(
                    f"{path}:{line_number} is not a valid IPv6 saddr row: {line.rstrip()!r}"
                ) from exc
    return active


def nibble_sample_addresses(
    prefix: str,
    rng: random.Random | None = None,
) -> tuple[str, ...]:
    """Generate MAPD fan-out samples for one candidate prefix.

    For prefixes with at least 4 host bits, one address is drawn from each
    4-bit subprefix ``[0-f]``, with the remaining host bits chosen uniformly at
    random. Prefixes with fewer than 16 addresses are enumerated completely.
    """
    network = ipaddress.ip_network(prefix, strict=False)
    network_int = int(network.network_address)
    host_bits = 128 - network.prefixlen
    if host_bits <= 0:
        return (str(network.network_address),)

    if host_bits < 4:
        return tuple(
            str(ipaddress.IPv6Address(network_int + index))
            for index in range(1 << host_bits)
        )

    random_bits = rng.getrandbits if rng is not None else secrets.randbits
    addresses = []
    for nibble in range(16):
        address_int = network_int | (nibble << (host_bits - 4))
        if host_bits > 4:
            address_int |= random_bits(host_bits - 4)
        addresses.append(str(ipaddress.IPv6Address(address_int)))
    return tuple(addresses)


def load_prefixes(path: str | os.PathLike[str]) -> list[str]:
    """Read IPv6 prefixes (one per line, ``#`` comments allowed)."""
    prefixes: list[str] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, 1):
            value = line.split("#", 1)[0].strip()
            if not value:
                continue
            try:
                prefix = str(ipaddress.ip_network(value, strict=False))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid prefix {value!r}") from exc
            if prefix not in seen:
                seen.add(prefix)
                prefixes.append(prefix)
    return prefixes


def load_hitlist_addresses(path: str | os.PathLike[str]) -> list[str]:
    """Read IPv6 addresses (one per line, ``#`` comments allowed)."""
    addresses: list[str] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, 1):
            value = line.split("#", 1)[0].strip()
            if not value:
                continue
            try:
                address = ipaddress.IPv6Address(value)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid IPv6 address {value!r}") from exc
            canonical = str(address)
            if canonical not in seen:
                seen.add(canonical)
                addresses.append(canonical)
    return addresses


def parse_prefix_lengths(value: str) -> tuple[int, ...]:
    """Parse the 4-bit-step prefix lengths used for hitlist MAPD."""
    lengths: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            length = int(token)
        except ValueError as exc:
            raise ValueError(f"invalid prefix length: {token!r}") from exc
        if not 1 <= length <= 128 or length % 4 != 0:
            raise ValueError(
                f"MAPD hitlist prefix lengths must be 4-bit steps in 1..128: {length}"
            )
        lengths.append(length)
    if not lengths:
        raise ValueError("at least one MAPD prefix length is required")
    return tuple(sorted(set(lengths)))


def candidates_from_prefixes(prefixes: Iterable[str]) -> list[MapdCandidate]:
    """Use each input prefix as a candidate (BGP-based MAPD mode)."""
    candidates: list[MapdCandidate] = []
    seen: set[str] = set()
    for raw_prefix in prefixes:
        network = ipaddress.ip_network(raw_prefix, strict=False)
        prefix = str(network)
        if prefix in seen:
            continue
        seen.add(prefix)
        candidates.append(
            MapdCandidate(prefix=prefix, level=network.prefixlen, target_count=0)
        )
    return candidates


def candidates_from_hitlist(
    addresses: Sequence[str],
    prefix_lengths: Sequence[int] = DEFAULT_HITLIST_PREFIX_LENGTHS,
    min_targets: int = DEFAULT_MIN_TARGETS,
) -> list[MapdCandidate]:
    """Map active hitlist addresses to multi-level candidate prefixes.

    Mirrors the paper: each address contributes to prefixes at every configured
    4-bit length; candidates with at least ``min_targets`` targets are probed,
    with /64 exempt from the minimum-target threshold.
    """
    if min_targets < 1:
        raise ValueError("min_targets must be positive")
    lengths = sorted(set(int(length) for length in prefix_lengths))
    for length in lengths:
        if not 1 <= length <= 128 or length % 4 != 0:
            raise ValueError(f"invalid MAPD prefix length: {length}")

    counts: dict[int, Counter[str]] = {length: Counter() for length in lengths}
    masks = {
        length: ((1 << length) - 1) << (128 - length)
        for length in lengths
    }
    for raw_address in addresses:
        address_int = int(ipaddress.IPv6Address(raw_address))
        for length in lengths:
            masked = address_int & masks[length]
            prefix = f"{ipaddress.IPv6Address(masked)}/{length}"
            counts[length][prefix] += 1

    candidates: list[MapdCandidate] = []
    for length in lengths:
        for prefix, count in counts[length].items():
            if length == 64 or count >= min_targets:
                candidates.append(
                    MapdCandidate(
                        prefix=prefix,
                        level=length,
                        target_count=count,
                    )
                )
    candidates.sort(key=lambda item: (item.level, item.prefix))
    return candidates


def required_responses(sample_count: int, response_threshold: float) -> int:
    if not 0.0 < response_threshold <= 1.0:
        raise ValueError("response_threshold must be in (0, 1]")
    return max(1, math.ceil(sample_count * response_threshold))


def evaluate_candidates(
    candidates: Sequence[MapdCandidate],
    backend: ProbeBackend,
    *,
    response_threshold: float = DEFAULT_RESPONSE_THRESHOLD,
    batch_size: int = DEFAULT_BATCH_SIZE,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Probe candidates with MAPD's 0-f fan-out and classify each prefix."""
    if not 0.0 < response_threshold <= 1.0:
        raise ValueError("response_threshold must be in (0, 1]")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    records: list[dict[str, Any]] = []
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        samples_by_candidate: list[tuple[str, ...]] = []
        address_owners: dict[str, list[int]] = defaultdict(list)
        for local_index, candidate in enumerate(batch):
            samples = nibble_sample_addresses(candidate.prefix, rng)
            samples_by_candidate.append(samples)
            for address in samples:
                address_owners[address].append(local_index)

        active = backend.probe(sorted(address_owners))
        for local_index, candidate in enumerate(batch):
            samples = samples_by_candidate[local_index]
            responsive = sum(address in active for address in samples)
            required = required_responses(len(samples), response_threshold)
            records.append(
                {
                    "prefix": candidate.prefix,
                    "level": candidate.level,
                    "target_count": candidate.target_count,
                    "probes": len(samples),
                    "responsive": responsive,
                    "required_responses": required,
                    "is_aliased": responsive >= required,
                }
            )
    return records


def filter_hitlist_addresses(
    addresses: Sequence[str],
    aliased_prefixes: Iterable[str],
) -> tuple[list[str], list[tuple[str, str]]]:
    """Filter hitlist addresses using longest-prefix match against aliases."""
    networks_by_length: dict[int, set[int]] = defaultdict(set)
    for raw_prefix in aliased_prefixes:
        network = ipaddress.ip_network(raw_prefix, strict=False)
        networks_by_length[network.prefixlen].add(int(network.network_address))

    lengths = sorted(networks_by_length, reverse=True)
    masks = {
        length: ((1 << length) - 1) << (128 - length)
        for length in lengths
    }
    kept: list[str] = []
    removed: list[tuple[str, str]] = []
    for raw_address in addresses:
        address = ipaddress.IPv6Address(raw_address)
        value = int(address)
        matched_prefix: str | None = None
        for length in lengths:
            masked = value & masks[length]
            if masked in networks_by_length[length]:
                matched_prefix = f"{ipaddress.IPv6Address(masked)}/{length}"
                break
        if matched_prefix is None:
            kept.append(str(address))
        else:
            removed.append((str(address), matched_prefix))
    return kept, removed


def _write_lines_atomic(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        for line in lines:
            output.write(line + "\n")
    os.replace(temporary_path, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Multi-Level Aliased Prefix Detection (MAPD): probe one random "
            "address in each 0-f 4-bit subprefix and mark a candidate aliased "
            "when all responses are received (16/16 by default)."
        )
    )
    parser.add_argument(
        "input",
        help="input prefix file (prefix mode) or IPv6 address file (hitlist mode)",
    )
    parser.add_argument(
        "--mode",
        choices=("prefix", "hitlist"),
        default="prefix",
        help="prefix: test each input prefix directly; hitlist: map addresses "
        "to /64../124 candidates (default: prefix)",
    )
    parser.add_argument(
        "--hitlist-lengths",
        default=",".join(str(length) for length in DEFAULT_HITLIST_PREFIX_LENGTHS),
        help="comma-separated 4-bit prefix lengths for hitlist mode (default: 64,68,...,124)",
    )
    parser.add_argument(
        "--min-targets",
        type=int,
        default=DEFAULT_MIN_TARGETS,
        help="minimum hitlist targets per candidate in hitlist mode; /64 is exempt (default: 100)",
    )
    parser.add_argument(
        "--response-threshold",
        type=float,
        default=DEFAULT_RESPONSE_THRESHOLD,
        help="fraction of responsive samples required to mark aliased (default: 1.0 = 16/16)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="number of candidate prefixes per ZMap batch (default: 1000)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("mapd_results.json"),
        help="path for per-candidate JSON results (default: mapd_results.json)",
    )
    parser.add_argument(
        "--aliased-output",
        type=Path,
        default=None,
        help="optional text file to write discovered aliased prefixes",
    )
    parser.add_argument(
        "--filtered-output",
        type=Path,
        default=None,
        help="hitlist mode only: write input addresses not covered by any aliased prefix",
    )
    parser.add_argument(
        "--protocol",
        choices=("icmp", "tcp", "udp"),
        default="icmp",
        help="probing protocol (default: icmp)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="TCP/UDP port; 0 chooses 80 for TCP and 53 for UDP",
    )
    parser.add_argument(
        "--dns-domain",
        default="example.com",
        help="DNS query name used for UDP/53 probing (default: example.com)",
    )
    parser.add_argument(
        "--interface",
        default=os.environ.get("GUNGNIR_INTERFACE"),
        help="outgoing interface (or GUNGNIR_INTERFACE)",
    )
    parser.add_argument(
        "--local-ipv6",
        default=os.environ.get("GUNGNIR_LOCAL_IPV6"),
        help="source IPv6 address (or GUNGNIR_LOCAL_IPV6)",
    )
    parser.add_argument(
        "--gateway-mac",
        default=os.environ.get("GUNGNIR_GATEWAY_MAC"),
        help="optional gateway MAC (or GUNGNIR_GATEWAY_MAC)",
    )
    parser.add_argument(
        "--zmap-path",
        default=os.environ.get("GUNGNIR_ZMAP_PATH") or str(DEFAULT_ZMAP),
        help="ZMapv6 binary path (or GUNGNIR_ZMAP_PATH)",
    )
    parser.add_argument(
        "--rate-pps",
        type=int,
        default=DEFAULT_RATE_PPS,
        help="ZMap packet rate in packets/s (default: 5000)",
    )
    parser.add_argument(
        "--use-sudo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="invoke ZMap through sudo -n (default: enabled)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional RNG seed for deterministic sample generation",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.rate_pps <= 0:
        parser.error("--rate-pps must be positive")
    if not 0.0 < args.response_threshold <= 1.0:
        parser.error("--response-threshold must be in (0, 1]")

    rng = random.Random(args.seed) if args.seed is not None else None
    input_addresses: list[str] | None = None
    if args.mode == "prefix":
        candidates = candidates_from_prefixes(load_prefixes(args.input))
    else:
        input_addresses = load_hitlist_addresses(args.input)
        lengths = parse_prefix_lengths(args.hitlist_lengths)
        candidates = candidates_from_hitlist(
            input_addresses,
            prefix_lengths=lengths,
            min_targets=args.min_targets,
        )

    if not args.interface or not args.local_ipv6:
        parser.error("--interface and --local-ipv6 (or GUNGNIR_* env vars) are required")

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

    records = evaluate_candidates(
        candidates,
        backend,
        response_threshold=args.response_threshold,
        batch_size=args.batch_size,
        rng=rng,
    )
    aliased_prefixes = sorted(
        (record["prefix"] for record in records if record["is_aliased"]),
        key=lambda value: (
            ipaddress.ip_network(value).prefixlen,
            int(ipaddress.ip_network(value).network_address),
        ),
    )
    total_probes = sum(int(record["probes"]) for record in records)
    level_counts = Counter(str(record["level"]) for record in records)

    payload: dict[str, Any] = {
        "algorithm": "MAPD",
        "reference": (
            "Gasser et al., Clusters in the Expanse: Understanding and "
            "Unbiasing IPv6 Hitlists, ACM IMC 2018, Section 5.1"
        ),
        "mode": args.mode,
        "protocol": args.protocol,
        "port": backend.port,
        "rate_pps": backend.rate_pps,
        "response_threshold": args.response_threshold,
        "candidate_count": len(records),
        "aliased_count": len(aliased_prefixes),
        "probe_packets": total_probes,
        "sixteen_probe_budget_units": total_probes / 16,
        "candidates_by_level": dict(sorted(level_counts.items(), key=lambda pair: int(pair[0]))),
        "aliased_prefixes": aliased_prefixes,
        "results": records,
    }

    if args.mode == "hitlist" and args.filtered_output is not None:
        assert input_addresses is not None
        kept, removed = filter_hitlist_addresses(input_addresses, aliased_prefixes)
        _write_lines_atomic(args.filtered_output, kept)
        payload["filtered_input_count"] = len(input_addresses)
        payload["filtered_removed_count"] = len(removed)
        payload["filtered_output"] = str(args.filtered_output)

    _write_json_atomic(args.output_json, payload)
    if args.aliased_output is not None:
        _write_lines_atomic(args.aliased_output, aliased_prefixes)

    print(
        f"MAPD mode={args.mode}; candidates={len(records)}; "
        f"aliased={len(aliased_prefixes)}; probes={total_probes}; "
        f"output={args.output_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
