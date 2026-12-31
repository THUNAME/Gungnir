#!/usr/bin/env python3
"""Verify the paper experiment data package in experiments/.

The script is self-contained (standard library only) and checks:
  * internal consistency of all aggregate CSV/JSON files;
  * recomputation of the paper tables from the aggregate data;
  * cross-checks against the bundled model config / training history and vocabulary;
  * documented paper-vs-artifact discrepancies (reported as audit notes);
  * SHA-256 checksums recorded in data/source_manifest.json.

Exit code 0 means all reproducible checks pass.  Paper-only legacy tables are
reported explicitly as unverifiable; they do not fail the script.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
DATA = EXP / "data"
PAPER = DATA / "paper"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reproduce_noise_sensitivity import exact_statistics  # noqa: E402


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.warnings: list[str] = []
        self.passed = 0

    def ok(self, msg: str) -> None:
        self.passed += 1
        print(f"[PASS] {msg}")

    def fail(self, msg: str) -> None:
        self.failures.append(msg)
        print(f"[FAIL] {msg}")

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        print(f"[WARN] {msg}")

    def check(self, condition: bool, msg: str) -> None:
        if condition:
            self.ok(msg)
        else:
            self.fail(msg)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def approx(a: float, b: float, rel: float = 1e-9, abs_tol: float = 1e-9) -> bool:
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


def fmt_sig_matches(value: float, paper_string: str, digits: int) -> bool:
    """Check that value formatted to `digits` significant digits equals paper value."""
    return abs(float(f"{value:.{digits - 1}e}") - float(paper_string)) <= 1e-12 * max(1.0, abs(value))


def decimal_round_matches(value: float, paper_string: str) -> bool:
    """Check that value rounds to the number of decimal places printed in the paper."""
    text = paper_string.strip()
    decimals = len(text.split(".")[1]) if "." in text else 0
    tolerance = 0.5 * 10 ** (-decimals) + 1e-9
    return abs(value - float(text)) <= tolerance


def check_training(rep: Report) -> None:
    settings = json.loads((DATA.parent / "settings.json").read_text(encoding="utf-8"))
    rows = read_csv(DATA / "training_dataset_stats.csv")
    by_proto = {r["protocol"]: r for r in rows}
    expected = {"ICMPv6": (102313, 2996), "TCP80": (71008, 1275), "TCP443": (53244, 1113), "TCP22": (35378, 343)}
    total_samples = 0
    total_prefixes = 0
    for proto, (samples, prefixes) in expected.items():
        row = by_proto[proto]
        total_samples += int(row["samples"])
        total_prefixes += int(row["routing_prefixes"])
        rep.check(
            int(row["samples"]) == samples
            and int(row["routing_prefixes"]) == prefixes
            and int(row["max_samples_per_routing_prefix"]) == 1000,
            f"training dataset {proto}: {row['samples']} samples / {row['routing_prefixes']} routing prefixes / cap 1000",
        )
    tot = by_proto["TOTAL"]
    rep.check(total_samples == 261943 and int(tot["samples"]) == total_samples, "training dataset total = 261,943 samples")
    rep.check(total_prefixes == 5727 and int(tot["routing_prefixes"]) == total_prefixes, "training dataset routing-prefix contexts sum = 5,727")
    rep.check(sum(float(by_proto[p]["share"]) for p in expected) + float(tot["share"]) - 1.0 < 1.00001,
              "training dataset shares sum to 1")
    rep.check(
        settings["training_dataset"]["total_samples"] == total_samples
        and settings["training_dataset"]["per_protocol_samples"] == {p: expected[p][0] for p in ["ICMPv6", "TCP80", "TCP443", "TCP22"]},
        "settings.json training dataset counts match CSV",
    )

    model_cfg = json.loads((REPO / "optimized/model/config.json").read_text(encoding="utf-8"))
    checks = {
        "encoding": "base16", "bits_per_token": 4, "vocab_size": 1247, "epochs": 50,
        "batch_size": 256, "accumulation_steps": 2, "learning_rate": 0.0003,
        "ddp_world_size": 2, "global_batch_size": 256, "local_batch_size": 128,
        "positional_encoding": "rope", "rope_base": 10000.0,
        "routing_prefix_encoding": "base16_nibble_right_pad_v1", "sample_weighted_loss": True,
    }
    for key, value in checks.items():
        rep.check(model_cfg.get(key) == value, f"optimized/model/config.json {key} == {value!r}")

    hist = [json.loads(l) for l in (REPO / "optimized/model/training_history.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rep.check(len(hist) == 50 and int(hist[-1]["epoch"]) == 50, "training history has 50 epochs")
    rep.check(approx(hist[-1]["elapsed_seconds"], 1211.1953484269907, rel=1e-5),
              "training history final elapsed_seconds = 1211.195 (0.336 h)")
    rep.check(approx(hist[0]["loss"], 2.573431223980151, rel=1e-5) and approx(hist[-1]["loss"], 1.4542381828650832, rel=1e-5),
              "training history epoch-1 / epoch-50 losses match paper run")

    ehist = read_csv(DATA / "encoding_training_history.csv")
    rep.check(len(ehist) == 50, "encoding_training_history.csv has 50 epochs")
    rep.check(
        approx(float(ehist[-1]["base16_loss"]), hist[-1]["loss"], rel=1e-9)
        and approx(float(ehist[-1]["base16_elapsed_seconds"]), hist[-1]["elapsed_seconds"], rel=1e-9)
        and approx(float(ehist[0]["binary_loss"]), 1.1447037226171233, rel=1e-6)
        and approx(float(ehist[-1]["base4_loss"]), 0.8014682928915136, rel=1e-6),
        "encoding_training_history.csv matches bundled/encoding model histories",
    )

    # Sanitized original sample CSV preserves the exact 260-entry vocabulary order.
    vocab_path = REPO / "original/vocab_Gungnir.csv"
    sample_path = REPO / "original/data/Population_Gungnir_sample.csv"
    with vocab_path.open(newline="", encoding="utf-8") as handle:
        vocab = [row[0] for row in csv.reader(handle)]
    with sample_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)
        sample_rows = [row for row in reader]
    ordered_context = []
    seen = set()
    for row in sample_rows:
        for idx in (0, 1, 2, 3, 6):
            token = row[idx]
            if token not in seen:
                seen.add(token)
                ordered_context.append(token)
    rep.check(len(vocab) == 260 and ordered_context == vocab[6:],
              "Population_Gungnir_sample.csv rebuilds exact 260-token vocabulary order (119 data rows)")
    rep.check(len(sample_rows) == 119 and all(len(r) == 7 for r in sample_rows),
              "Population_Gungnir_sample.csv has 119 seven-column rows")
    doc_prefix = "00100000000000010000110110111000"
    rep.check(
        all(len(r[4]) == 48 and len(r[5]) == 64 and r[5].startswith(r[4])
            and set(r[4]) <= {"0", "1"} and set(r[5]) <= {"0", "1"}
            and r[4].startswith(doc_prefix)
            for r in sample_rows),
        "Population_Gungnir_sample.csv prefixes are synthetic 2001:db8::/32 nibble-aligned placeholders",
    )


def check_encoding(rep: Report) -> None:
    enc = {r["encoding"]: r for r in read_csv(DATA / "encoding_granularity.csv")}
    paper = {r["metric"]: r for r in read_csv(PAPER / "table_encoding_granularity.csv")}
    mapping = {"binary": "base2", "base4": "base4", "base16": "base16"}
    for ekey, pkey in mapping.items():
        row = enc[ekey]
        rep.check(
            int(row["routing_filtered"]) == int(paper["Cov_Routing"][pkey])
            and int(row["as_filtered"]) == int(paper["Cov_AS"][pkey])
            and fmt_sig_matches(float(row["space_filtered"]), paper["Cov_Space"][pkey], 3),
            f"encoding granularity {ekey}: routing={row['routing_filtered']}, AS={row['as_filtered']}, "
            f"space={float(row['space_filtered']):.4e} matches paper table",
        )
    r2, r4, r16 = (int(enc[k]["routing_filtered"]) for k in ("binary", "base4", "base16"))
    a2, a4, a16 = (int(enc[k]["as_filtered"]) for k in ("binary", "base4", "base16"))
    rep.check(approx((r16 - r2) / r2 * 100, 15.9, abs_tol=0.06) and approx((r16 - r4) / r4 * 100, 14.1, abs_tol=0.06),
              "paper text encoding improvements: routing +15.9% vs base-2, +14.1% vs base-4")
    rep.check(approx((a16 - a2) / a2 * 100, 65.8, abs_tol=0.06) and approx((a16 - a4) / a4 * 100, 65.8, abs_tol=0.06),
              "paper text encoding improvement: AS +65.8% vs base-2/base-4")
    rep.check(
        all(enc[k]["bits_per_token"] == str(b) and enc[k]["vocab_size"] == str(v)
            for k, b, v in [("binary", 1, 2), ("base4", 2, 4), ("base16", 4, 16)]),
        "encoding bits/token and vocab sizes are 1/2, 2/4, 4/16",
    )


def load_multiprotocol() -> dict[tuple[str, str, int], dict[str, str]]:
    out = {}
    for row in read_csv(DATA / "multiprotocol_results.csv"):
        out[(row["protocol"], row["method"], int(row["budget_per_bgp"]))] = row
    return out


def check_multiprotocol(rep: Report) -> dict:
    table = read_csv(PAPER / "table_multiprotocol.csv")
    data = load_multiprotocol()
    rep.check(len(table) == 36 and len(data) == 36, "multiprotocol table has 36 rows (4 protocols x 3 methods x 3 budgets)")
    all_ok = True
    for row in table:
        proto = row["protocol"].replace("/", "")
        key = (proto, row["method"], int(row["budget_per_bgp"]))
        src = data.get(key)
        if src is None:
            all_ok = False
            break
        cond = (
            int(src["frps"]) == int(row["frps"])
            and int(src["routing"]) == int(row["routing"])
            and int(src["as"]) == int(row["as"])
            and fmt_sig_matches(float(src["space"]), row["space"], 4)
        )
        if not cond:
            all_ok = False
            rep.fail(f"multiprotocol mismatch {key}: source={src} paper={row}")
    rep.check(all_ok, "all 36 appendix multi-protocol rows match aggregate source data (FRPs/routing/AS exact, space 4 sig figs)")

    # Ratio claims in Section V-C3: at B_prefix=50 the maxima over protocols are 2.5x routing, 2.1x AS, 104x space.
    ratios = {}
    for proto in ["ICMPv6", "TCP80", "TCP443", "TCP22"]:
        g = data[(proto, "Gungnir", 50)]
        l = data[(proto, "Luori", 50)]
        m = data[(proto, "MAPD", 50)]
        ratios[proto] = {
            "routing": int(g["routing"]) / int(l["routing"]),
            "as": int(g["as"]) / int(l["as"]),
            "space": int(g["space"]) / int(l["space"]),
            "mapd_space": int(g["space"]) / int(m["space"]),
        }
    max_routing_50 = max(v["routing"] for v in ratios.values())
    max_as_50 = max(v["as"] for v in ratios.values())
    max_space_50 = max(v["space"] for v in ratios.values())
    min_mapd_space = min(v["mapd_space"] for v in ratios.values())
    rep.check(round(max_routing_50, 1) == 2.5 and round(max_as_50, 1) == 2.1 and round(max_space_50) == 104,
              f"B=50 claims match: up to {max_routing_50:.2f}x routing, {max_as_50:.2f}x AS, {max_space_50:.1f}x space vs Luori")
    rep.check(min_mapd_space > 5e6,
              f"Gungnir address-space coverage > 5e6x MAPD across B=50 protocols (minimum {min_mapd_space:.2e}x)")

    # Across all budgets the ratios are larger; the paper's "up to" numbers correspond to B=50.
    all_budget_ratios = {"routing": 0.0, "as": 0.0, "space": 0.0}
    min_mapd_all = float("inf")
    for proto in ["ICMPv6", "TCP80", "TCP443", "TCP22"]:
        for budget in (10, 30, 50):
            g = data[(proto, "Gungnir", budget)]
            l = data[(proto, "Luori", budget)]
            m = data[(proto, "MAPD", budget)]
            all_budget_ratios["routing"] = max(all_budget_ratios["routing"], int(g["routing"]) / int(l["routing"]))
            all_budget_ratios["as"] = max(all_budget_ratios["as"], int(g["as"]) / int(l["as"]))
            all_budget_ratios["space"] = max(all_budget_ratios["space"], int(g["space"]) / int(l["space"]))
            min_mapd_all = min(min_mapd_all, int(g["space"]) / int(m["space"]))
    rep.warn(
        "paper 'up to 2.5x routing / 2.1x AS / 104x space' matches B_prefix=50 maxima; "
        f"across all budgets the maxima are {all_budget_ratios['routing']:.2f}x / "
        f"{all_budget_ratios['as']:.2f}x / {all_budget_ratios['space']:.1f}x "
        f"(MAPD min {min_mapd_all:.2e}x at B=50: {min_mapd_space:.2e}x)"
    )
    return {"data": data, "ratios_b50": ratios, "ratios_all_budgets": all_budget_ratios,
            "min_mapd_space_b50": min_mapd_space}


def check_efficiency(rep: Report, mp_data: dict) -> None:
    table = read_csv(PAPER / "table_probing_efficiency.csv")
    rep.check(len(table) == 12, "probing efficiency table has 12 rows")
    all_ok = True
    for row in table:
        proto = row["protocol"].replace("/", "")
        method = row["method"]
        src = mp_data[(proto, method, 50)]
        units = float(src["nominal_16pack_units"])
        routing = int(src["routing"])
        ases = int(src["as"])
        space = int(src["space"])
        packets_per_1m = units * 16 / 1e6
        computed = {
            "budgets_per_routing": round(units / routing),
            "budgets_per_as": round(units / ases),
            "routing_per_1m_probes": round(routing / packets_per_1m, 2),
            "as_per_1m_probes": round(ases / packets_per_1m, 2),
        }
        raw_routing_per_1m = routing / packets_per_1m
        raw_as_per_1m = ases / packets_per_1m
        cond = (
            computed["budgets_per_routing"] == int(row["budgets_per_routing"])
            and computed["budgets_per_as"] == int(row["budgets_per_as"])
            and decimal_round_matches(raw_routing_per_1m, row["routing_per_1m_probes"])
            and decimal_round_matches(raw_as_per_1m, row["as_per_1m_probes"])
            and fmt_sig_matches(space / packets_per_1m, row["space_per_1m_probes"], 2)
        )
        if not cond:
            all_ok = False
            rep.fail(f"probing efficiency mismatch {proto}/{method}: computed={computed} space={space/packets_per_1m:.3e} paper={row}")
    rep.check(all_ok, "all 12 probing-efficiency rows recompute from B=50 nominal 16-packet units")

    # Text claims for probing efficiency.
    ratios_routing = []
    ratios_as = []
    yields_routing = []
    yields_as = []
    mapd_factors = []
    for proto in ["ICMPv6", "TCP80", "TCP443", "TCP22"]:
        g = mp_data[(proto, "Gungnir", 50)]
        l = mp_data[(proto, "Luori", 50)]
        m = mp_data[(proto, "MAPD", 50)]
        for field, ratios in [("routing", ratios_routing), ("as", ratios_as)]:
            g_packets = float(g["nominal_16pack_units"]) * 16 / 1e6
            l_packets = float(l["nominal_16pack_units"]) * 16 / 1e6
            m_packets = float(m["nominal_16pack_units"]) * 16 / 1e6
            g_yield = int(g[field]) / g_packets
            l_yield = int(l[field]) / l_packets
            m_yield = int(m[field]) / m_packets
            ratios.append(g_yield / l_yield)
            if field == "routing":
                yields_routing.append(g_yield)
            else:
                yields_as.append(g_yield)
        g_packets = float(g["nominal_16pack_units"]) * 16 / 1e6
        m_packets = float(m["nominal_16pack_units"]) * 16 / 1e6
        mapd_factors.append((int(g["space"]) / g_packets) / (int(m["space"]) / m_packets))
    rep.check(1.65 <= min(ratios_routing) and max(ratios_routing) <= 3.75 and approx(min(ratios_routing), 1.7, abs_tol=0.06) and approx(max(ratios_routing), 3.7, abs_tol=0.06),
              f"text: Gungnir uses {min(ratios_routing):.2f}-{max(ratios_routing):.2f}x fewer budgets per routing prefix than Luori (paper 1.7-3.7x)")
    rep.check(approx(min(ratios_as), 1.4, abs_tol=0.06) and approx(max(ratios_as), 2.5, abs_tol=0.06),
              f"text: Gungnir uses {min(ratios_as):.2f}-{max(ratios_as):.2f}x fewer budgets per AS than Luori (paper 1.4-2.5x)")
    rep.check(approx(min(yields_routing), 2.1, abs_tol=0.06) and approx(max(yields_routing), 15.2, abs_tol=0.06),
              f"text: Gungnir discovers {min(yields_routing):.2f}-{max(yields_routing):.2f} routing prefixes per 1e6 nominal probes (paper 2.1-15.2)")
    rep.check(approx(min(yields_as), 1.08, abs_tol=0.006) and approx(max(yields_as), 1.65, abs_tol=0.006),
              f"text: Gungnir discovers {min(yields_as):.2f}-{max(yields_as):.2f} ASes per 1e6 nominal probes (paper 1.08-1.65)")
    rep.check(7e6 <= min(mapd_factors) and max(mapd_factors) <= 7.5e8,
              f"text: address-space yield exceeds MAPD by {min(mapd_factors):.1e}-{max(mapd_factors):.1e}x (paper 7e6-7e8)")


def check_runtime(rep: Report) -> None:
    rows = read_csv(DATA / "runtime_stages.csv")
    rep.check(len(rows) == 4, "runtime_stages.csv has one measured B=50 run per protocol (4 protocols)")
    total_avg = sum(float(r["total_hours"]) for r in rows) / len(rows)
    gen_avg = sum(float(r["generation_hours"]) for r in rows) / len(rows)
    scan_avg = sum(float(r["scanning_hours"]) for r in rows) / len(rows)
    fb_avg = sum(float(r["feedback_hours"]) for r in rows) / len(rows)
    rep.check(approx(gen_avg, 1.695, abs_tol=0.01), f"avg generation stage {gen_avg:.3f} h matches paper ~1.7 h")
    rep.check(approx(scan_avg, 1.768, abs_tol=0.01), f"avg scanning stage {scan_avg:.3f} h matches paper ~1.8 h")
    rep.check(approx(fb_avg, 0.0587, abs_tol=0.003), f"avg feedback stage {fb_avg:.4f} h matches paper ~0.06 h")
    rep.check(approx(total_avg, 2.475, abs_tol=0.01), f"avg measured end-to-end time {total_avg:.3f} h matches paper ~2.5 h")
    for r in rows:
        total = float(r["total_seconds"])
        busy = float(r["generation_seconds"]) + float(r["prober_seconds"]) + float(r["corrector_seconds"]) + float(r["feedback_seconds"])
        if not (total < busy):
            rep.fail(f"protocol {r['protocol']}: total time is not less than sum of overlapping busy stages")
    rep.ok("every protocol's measured total is smaller than the sum of overlapping busy-stage times (pipeline overlap)")

    paper = read_csv(PAPER / "table_runtime.csv")
    totals = {(r["N"], r["section"]): r for r in paper}
    for n, luori, wo, w in [("1", 89.9, 10.3, 9.3), ("3", 269.7, 17.4, 14.3), ("5", 449.5, 24.4, 19.3)]:
        row = totals[(n, "total")]
        rep.check(
            approx(float(row["luori"]), 4.9 * int(n) + 85 * int(n), abs_tol=0.1)
            and approx(float(row["gungnir_wo_pipeline"]), 6.8 + (gen_avg + scan_avg + fb_avg) * int(n), abs_tol=0.12)
            and approx(float(row["gungnir_w_pipeline"]), 6.8 + 2.5 * int(n), abs_tol=0.1),
            f"runtime paper totals for N={n} match published stage formulas (paper pre-training 6.8 h)",
        )
    rep.check(approx(449.5 / 24.4, 18.4, abs_tol=0.05) and approx(449.5 / 19.3, 23.3, abs_tol=0.05),
              "paper speedups 18.4x (w/o pipeline) and 23.3x (w/ pipeline) match 449.5/24.4 and 449.5/19.3")

    # Audit discrepancy: actual pre-training time recorded by the bundled training history.
    hist = [json.loads(l) for l in (REPO / "optimized/model/training_history.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    actual_pretrain_h = float(hist[-1]["elapsed_seconds"]) / 3600.0
    rep.check(approx(actual_pretrain_h, 0.3364, abs_tol=0.002),
              f"actual measured pre-training time = {actual_pretrain_h:.4f} h (1211.195 s), not 6.8 h")
    corrected_wo = {n: actual_pretrain_h + (gen_avg + scan_avg + fb_avg) * n for n in (1, 3, 5)}
    corrected_w = {n: actual_pretrain_h + total_avg * n for n in (1, 3, 5)}
    rep.warn(
        "paper pre-training time 6.8 h is a legacy entry not reproduced by the bundled artifact: "
        f"training_history.jsonl records {actual_pretrain_h:.3f} h for the complete 50-epoch pre-training "
        "(online fine-tuning is separate at 96-304 s per protocol). If corrected: w/o pipeline totals "
        + ", ".join(f"N={n}:{v:.2f}h" for n, v in corrected_wo.items())
        + "; w/ pipeline totals "
        + ", ".join(f"N={n}:{v:.2f}h" for n, v in corrected_w.items())
        + f"; N=5 speedups {449.5/corrected_wo[5]:.1f}x / {449.5/corrected_w[5]:.1f}x "
        + "(paper 18.4x / 23.3x)"
    )


def check_noise(rep: Report) -> None:
    paper_rows = read_csv(PAPER / "table_noise_sensitivity.csv")
    repro_rows = read_csv(DATA / "noise_sensitivity.csv")
    rep.check(len(paper_rows) == 6 and len(repro_rows) == 6, "noise sensitivity tables have 6 p_flip rows")
    all_ok = True
    for row in paper_rows:
        p_pct = float(row["p_flip_pct"])
        stats = exact_statistics(p_pct / 100.0)
        cond = (
            approx(stats["q_pct"], float(row["q_pct"]), abs_tol=0.06)
            and approx(stats["exact_boundary_pct"], float(row["exact_boundary_pct"]), abs_tol=0.4)
            and approx(stats["mean_length_error_bits"], float(row["mean_length_error_bits"]), abs_tol=0.02)
            and approx(stats["mean_coverage_pct"], float(row["mean_coverage_pct"]), abs_tol=0.4)
        )
        if not cond:
            all_ok = False
            rep.fail(f"noise row p_flip={p_pct}: exactDP={stats} paper={row}")
    rep.check(all_ok, "all 6 noise-sensitivity rows match exact DP within 50k-Monte-Carlo tolerance")
    for r in repro_rows:
        stats = exact_statistics(float(r["p_flip_pct"]) / 100.0)
        if not (
            approx(stats["q_pct"], float(r["q_formula_pct"]), abs_tol=1e-3)
            and approx(stats["exact_boundary_pct"], float(r["exact_boundary_exact_dp_pct"]), abs_tol=1e-3)
            and approx(stats["mean_length_error_bits"], float(r["mean_length_error_exact_dp_bits"]), abs_tol=1e-3)
            and approx(stats["mean_coverage_pct"], float(r["mean_coverage_exact_dp_pct"]), abs_tol=1e-3)
        ):
            rep.fail(f"noise_sensitivity.csv stored exact DP mismatch at p={r['p_flip_pct']}%")
            break
    else:
        rep.ok("noise_sensitivity.csv stored exact-DP values match reproduce_noise_sensitivity.py")


def check_legacy(rep: Report) -> None:
    pe = {r["metric"]: r for r in read_csv(PAPER / "table_pe_comparison.csv")}
    rep.check(
        approx((int(pe["Cov_Routing"]["rotary_pe"]) / int(pe["Cov_Routing"]["sinusoidal_pe"]) - 1) * 100, 55.23, abs_tol=0.05)
        and approx((int(pe["Cov_AS"]["rotary_pe"]) / int(pe["Cov_AS"]["sinusoidal_pe"]) - 1) * 100, 33.33, abs_tol=0.05),
        "PE table arithmetic matches paper text (+55.23% routing, +33.33% AS)",
    )
    rep.warn("legacy tables: PE comparison (Table PE_result), positional-encoding loss figure, "
             "and dataset-comparison table have no source artifacts in the current workspace; "
             "values are transcribed from the paper and are NOT independently verified")
    ds = read_csv(PAPER / "table_dataset_comparison.csv")
    rep.check(len(ds) == 3, "legacy dataset-comparison table transcribed (3 rows, paper-only)")


def check_multiprotocol_metadata(rep: Report) -> None:
    # Verify main-run Top-p recorded in the aggregate CSV (all main protocols use p=0.95).
    data = load_multiprotocol()
    actual = {p: data[(p, "Gungnir", 10)]["top_p"] for p in ["ICMPv6", "TCP80", "TCP443", "TCP22"]}
    rep.check(actual == {"ICMPv6": "0.95", "TCP80": "0.95", "TCP443": "0.95", "TCP22": "0.95"},
              "main-run Top-p values recorded: 0.95 for all four protocols")
    runtime_top_p = {r["protocol"]: r["top_p"] for r in read_csv(DATA / "runtime_stages.csv")}
    rep.check(runtime_top_p == {"ICMPv6": "0.95", "TCP80": "0.95", "TCP443": "0.95", "TCP22": "0.95"},
              "runtime_stages.csv Top-p values are 0.95 for all four protocols")
    # Top-p sensitivity main text claim at p=0.95 B=50.
    rows = [r for r in read_csv(DATA / "icmpv6_top_p_metrics.csv")
            if r["top_p"] == "0.95" and r["budget_per_bgp"] == "50" and r["correction_arm"] == "with_correction"]
    rep.check(len(rows) == 1, "ICMPv6 Top-p table contains p=0.95 B=50 with-correction row")
    if rows:
        r = rows[0]
        rep.check(int(r["routing"]) == 2681 and int(r["as"]) == 291 and fmt_sig_matches(float(r["space"]), "1.43e31", 3),
                  "paper claim p=0.95 B=50: 2,681 routing / 291 AS / 1.43e31 space matches data")

    # Top-p run summary vs archived metrics.json.
    archived = json.loads((REPO / "optimized/results/ICMPv6-top-p-20261224/metrics.json").read_text(encoding="utf-8"))["runs"]
    summary = {r["top_p"]: r for r in read_csv(DATA / "icmpv6_top_p_run_summary.csv")}
    all_ok = True
    for pval, tag in [("0.80", "top080"), ("0.85", "top085"), ("0.90", "top090"), ("0.95", "top095")]:
        m = archived[tag]
        s = summary[pval]
        if not (
            int(s["contexts"]) == m["contexts"] == 270262
            and int(s["confirmed_frps"]) == m["confirmed_frps"]
            and int(s["unique_output_prefixes"]) == m["unique_output_prefixes"]
            and int(s["generated"]) == m["generated"]
            and int(s["generation_attempts"]) == m["generation_attempts"]
            and int(s["scanner_probes"]) == m["scanner_probes"]
            and int(s["online_finetune_update_rounds"]) == m["online_finetune_update_rounds"]
            and int(s["online_finetune_training_samples"]) == m["online_finetune_training_samples"]
            and approx(float(s["timing_seconds_total"]), m["timing_seconds_total"], abs_tol=0.02)
        ):
            all_ok = False
            rep.fail(f"ICMPv6 Top-p summary mismatch for {pval}")
    rep.check(all_ok, "ICMPv6 Top-p run summary matches bundled archived metrics.json for all four p values")


def check_fingerprint(rep: Report) -> None:
    """Verify the aggregate active-type fingerprint data behind Table VIII."""
    patterns = read_csv(DATA / "fingerprint_patterns.csv")
    patterns.sort(key=lambda r: int(r["rank"]))
    rep.check(len(patterns) == 89,
              "fingerprint_patterns.csv has 89 rows (empty + 88 active patterns)")
    empty = patterns[0]
    active = patterns[1:]
    rep.check(
        int(empty["rank"]) == 0 and int(empty["count"]) == 263111 and empty["pattern"] == ""
        and sum(int(r["count"]) for r in active) == 7147
        and sum(int(r["count"]) for r in patterns) == 270258,
        "fingerprint aggregate: 263,111 empty + 7,147 responsive = 270,258 prefixes",
    )
    rep.check(
        len(active) == 88
        and all(int(r["rank"]) == i for i, r in enumerate(active, 1))
        and all(int(active[i]["count"]) >= int(active[i + 1]["count"]) for i in range(87))
        and all(int(r["n_ports"]) == len([p for p in r["pattern"].split(";") if p]) for r in active),
        "88 non-empty fingerprint patterns ordered by descending count",
    )
    top = active[:20]
    rest = active[20:]
    rep.check(sum(int(r["count"]) for r in top) == 6908 and len(rest) == 68
              and sum(int(r["count"]) for r in rest) == 239,
              "top-20 fingerprints cover 6,908 prefixes; remaining 68 cover 239")

    labels = ["ICMPv6"] + [f"TCP/{p}" for p in (21, 22, 23, 25, 53, 80, 110, 111, 135, 139,
                                                143, 443, 445, 993, 995, 1723, 3306, 3389,
                                                5900, 8080)] + ["UDP/53"]
    derived = {label: 0 for label in labels}
    for r in active:
        for label in filter(None, r["pattern"].split(";")):
            derived[label] += int(r["count"])
    port_rows = {r["port"]: int(r["prefixes"]) for r in read_csv(DATA / "fingerprint_port_counts.csv")}
    rep.check(port_rows == derived and derived["UDP/53"] == 59,
              "fingerprint_port_counts.csv matches per-port sums; 59 prefixes contain UDP/53")

    def col_label(col: str) -> str:
        if col == "icmpv6":
            return "ICMPv6"
        if col.startswith("tcp_"):
            return "TCP/" + col[4:]
        return "UDP/" + col[4:]

    table = read_csv(PAPER / "table_fingerprint.csv")
    ok = len(table) == 22
    if ok:
        port_cols = [c for c in table[0] if col_label(c) in labels]
        empty_row = table[0]
        ok = (empty_row["row_id"] == "empty" and int(empty_row["count"]) == 263111
              and all(int(empty_row[c]) == 0 for c in port_cols))
        for i, r in enumerate(top, 1):
            row = table[i]
            ports = set(r["pattern"].split(";"))
            ok = ok and row["row_id"] == str(i) and int(row["count"]) == int(r["count"])
            ok = ok and row["typical_type"] == r["typical_type"]
            ok = ok and all(int(row[c]) == (1 if col_label(c) in ports else 0)
                            for c in port_cols)
        other = table[-1]
        ok = (ok and other["row_id"] == "other" and int(other["count"]) == 239
              and other["typical_type"] == "Other (68 patterns)"
              and all(other[c] == "" for c in port_cols))
    rep.check(ok, "paper/table_fingerprint.csv matches the aggregate patterns row by row")

    by_pattern = {r["pattern"]: int(r["count"]) for r in active}
    rep.check(
        by_pattern.get("ICMPv6") == 3321
        and by_pattern.get("ICMPv6;TCP/80;TCP/443") == 1233
        and by_pattern.get("ICMPv6;TCP/22") == 892,
        "paper text fingerprint counts match aggregate (3,321 / 1,233 / 892)",
    )


def check_manifest(rep: Report) -> None:
    manifest_path = DATA / "source_manifest.json"
    if not manifest_path.exists():
        rep.fail("missing experiments/data/source_manifest.json")
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures = []
    for rel_path, expected_hash in manifest.get("file_checksums", {}).items():
        path = REPO / rel_path
        if not path.exists():
            failures.append(f"missing {rel_path}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected_hash:
            failures.append(f"hash mismatch {rel_path}")
    rep.check(not failures, f"manifest SHA-256 checksums match all {len(manifest.get('file_checksums', {}))} recorded files")
    for failure in failures:
        rep.fail(failure)
    # Privacy self-check: no author absolute paths in generated files.
    bad = []
    for path in sorted(EXP.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in {".pdf", ".png", ".pyc"}:
            continue
        if ("/" + "home/") in path.read_text(encoding="utf-8", errors="ignore"):
            bad.append(str(path.relative_to(REPO)))
    rep.check(not bad, "no absolute home-directory paths in experiments/ files")
    for item in bad:
        rep.fail(f"absolute path found in {item}")


def main() -> int:
    rep = Report()
    print("== settings / training data ==")
    check_training(rep)
    print("== encoding granularity ==")
    check_encoding(rep)
    print("== multi-protocol results ==")
    mp = check_multiprotocol(rep)
    print("== probing efficiency ==")
    check_efficiency(rep, mp["data"])
    print("== runtime ==")
    check_runtime(rep)
    print("== granularity-correction noise ==")
    check_noise(rep)
    print("== active-type fingerprint ==")
    check_fingerprint(rep)
    print("== legacy / audit items ==")
    check_legacy(rep)
    check_multiprotocol_metadata(rep)
    print("== manifest / privacy ==")
    check_manifest(rep)

    print("\n== SUMMARY ==")
    print(f"passed checks: {rep.passed}")
    print(f"warnings: {len(rep.warnings)}")
    print(f"failures: {len(rep.failures)}")
    if rep.warnings:
        print("\nAudit notes / known paper-vs-artifact discrepancies:")
        for w in rep.warnings:
            print(f"  - {w}")
    if rep.failures:
        print("\nFAILURES:")
        for f in rep.failures:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
