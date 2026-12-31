#!/usr/bin/env python3
"""Recompute and verify the aggregate active-type fingerprint data (Table VIII).

The package ships aggregate counts only (no IPv6 prefix lists).  From
``fingerprint_patterns.csv`` this script re-derives every number used by the
fingerprint table and the corresponding text:

  * 270,258 BGP-announced prefixes = 263,111 prefixes without any responsive
    protocol-port combination + 7,147 responsive prefixes;
  * 88 distinct non-empty port-set patterns;
  * the 20 most frequent patterns cover 6,908 prefixes; the remaining 68
    patterns cover 239 prefixes;
  * per-port prefix counts (``fingerprint_port_counts.csv``);
  * the paper table transcription ``data/paper/table_fingerprint.csv``
    (empty row + top-20 rows + Other row) matches the aggregate patterns;
  * counts quoted in the text: 3,321 (ICMPv6-only), 1,233
    (ICMPv6+TCP/80+TCP/443), 892 (ICMPv6+TCP/22), and 59 prefixes with UDP/53.

Exit code 0 means all checks pass.  Standard library only.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
DATA = EXP / "data"
PAPER = DATA / "paper"

PORT_COLS = ["icmpv6"] + [
    f"tcp_{p}"
    for p in (21, 22, 23, 25, 53, 80, 110, 111, 135, 139, 143, 443, 445,
              993, 995, 1723, 3306, 3389, 5900, 8080)
] + ["udp_53"]
PORT_LABELS = ["ICMPv6"] + [
    f"TCP/{p}"
    for p in (21, 22, 23, 25, 53, 80, 110, 111, 135, 139, 143, 443, 445,
              993, 995, 1723, 3306, 3389, 5900, 8080)
] + ["UDP/53"]
LABEL_TO_COL = dict(zip(PORT_LABELS, PORT_COLS))

TOTAL_PREFIXES = 270_258
EMPTY_PREFIXES = 263_111
RESPONSIVE_PREFIXES = 7_147
ACTIVE_PATTERNS = 88
TOP_N = 20


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_patterns() -> list[dict[str, str]]:
    rows = read_csv(DATA / "fingerprint_patterns.csv")
    rows.sort(key=lambda r: int(r["rank"]))
    return rows


def pattern_ports(pattern: str) -> set[str]:
    return {p for p in pattern.split(";") if p}


def main() -> int:
    failures: list[str] = []
    passes = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal passes
        if cond:
            passes += 1
            print(f"[PASS] {msg}")
        else:
            failures.append(msg)
            print(f"[FAIL] {msg}")

    patterns = load_patterns()
    check(len(patterns) == ACTIVE_PATTERNS + 1,
          f"fingerprint_patterns.csv has {len(patterns)} rows (empty + {ACTIVE_PATTERNS} active)")
    empty = next(r for r in patterns if int(r["rank"]) == 0)
    active = [r for r in patterns if int(r["rank"]) > 0]
    check(int(empty["count"]) == EMPTY_PREFIXES and empty["pattern"] == "",
          "empty pattern holds 263,111 prefixes")
    check(sum(int(r["count"]) for r in patterns) == TOTAL_PREFIXES,
          "pattern counts sum to 270,258 prefixes")
    check(sum(int(r["count"]) for r in active) == RESPONSIVE_PREFIXES,
          "non-empty patterns sum to 7,147 responsive prefixes")
    check(len(active) == ACTIVE_PATTERNS and
          all(int(r["rank"]) == i for i, r in enumerate(active, 1)),
          "exactly 88 non-empty patterns with dense rank 1..88")
    check(all(int(active[i]["count"]) >= int(active[i + 1]["count"])
              for i in range(len(active) - 1)),
          "patterns are ordered by descending count")
    check(all(int(r["n_ports"]) == len(pattern_ports(r["pattern"])) for r in active),
          "n_ports matches pattern length")

    top = active[:TOP_N]
    rest = active[TOP_N:]
    top_sum = sum(int(r["count"]) for r in top)
    rest_sum = sum(int(r["count"]) for r in rest)
    check(top_sum == 6_908, "top-20 patterns cover 6,908 prefixes")
    check(len(rest) == 68 and rest_sum == 239,
          "remaining 68 patterns cover 239 prefixes")

    # Per-port totals derived from patterns must equal the bundled port summary.
    derived = {label: 0 for label in PORT_LABELS}
    for r in active:
        for label in pattern_ports(r["pattern"]):
            derived[label] += int(r["count"])
    port_rows = {r["port"]: int(r["prefixes"]) for r in read_csv(DATA / "fingerprint_port_counts.csv")}
    check(port_rows == derived and list(port_rows) == PORT_LABELS,
          "fingerprint_port_counts.csv matches per-port sums of the patterns")
    check(derived["UDP/53"] == 59, "59 prefixes contain UDP/53")

    # Paper table transcription check (empty + top-20 + other).
    table = read_csv(PAPER / "table_fingerprint.csv")
    expected_header = ["row_id"] + PORT_COLS + ["count", "typical_type"]
    check(list(table[0].keys()) == expected_header,
          "paper/table_fingerprint.csv has the expected columns")
    check(len(table) == TOP_N + 2, "paper table has empty + top-20 + Other rows")
    ok = True
    empty_row = table[0]
    if empty_row["row_id"] != "empty" or int(empty_row["count"]) != EMPTY_PREFIXES:
        ok = False
    if any(int(empty_row[c]) != 0 for c in PORT_COLS):
        ok = False
    for i, r in enumerate(top, 1):
        row = table[i]
        ports = pattern_ports(r["pattern"])
        if row["row_id"] != str(i) or int(row["count"]) != int(r["count"]):
            ok = False
        if row["typical_type"] != r["typical_type"]:
            ok = False
        for col, label in zip(PORT_COLS, PORT_LABELS):
            if int(row[col]) != (1 if label in ports else 0):
                ok = False
    other = table[-1]
    if (other["row_id"] != "other" or int(other["count"]) != rest_sum
            or other["typical_type"] != "Other (68 patterns)"):
        ok = False
    if any(other[c] != "" for c in PORT_COLS):
        ok = False
    check(ok, "paper/table_fingerprint.csv matches the aggregate patterns row by row")

    by_pattern = {r["pattern"]: int(r["count"]) for r in active}
    check(by_pattern.get("ICMPv6") == 3_321, "ICMPv6-only pattern has 3,321 prefixes")
    check(by_pattern.get("ICMPv6;TCP/80;TCP/443") == 1_233,
          "ICMPv6+TCP/80+TCP/443 pattern has 1,233 prefixes")
    check(by_pattern.get("ICMPv6;TCP/22") == 892,
          "ICMPv6+TCP/22 pattern has 892 prefixes")

    print(f"\npassed checks: {passes}")
    if failures:
        print(f"failures: {len(failures)}")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("failures: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
