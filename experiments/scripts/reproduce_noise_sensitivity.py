#!/usr/bin/env python3
"""Reproduce the granularity-correction noise sensitivity table.

The paper reports a Monte Carlo replay (50,000 trials) of Algorithm 1 for a
/48 BGP prefix, predicted /64 FRP, and true /60 FRP.  This script computes the
same quantities deterministically with an exact dynamic program over the small
state space (lp, l_c, l*), and can optionally run the Monte Carlo replay.

Independent false negatives with single-address flip probability p_flip give
an active-round failure probability q = 1 - (1 - p_flip)^16.
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def exact_statistics(p_flip: float, l_bgp: int = 48, l_pred: int = 64, l_true: int = 60) -> dict:
    """Exact expectation of Algorithm 1 under independent false negatives."""
    lc0 = (l_pred - l_bgp) // 2
    lp0 = l_pred - lc0
    states = {(lp0, lc0, l_pred): 1.0}
    while True:
        nxt: dict[tuple[int, int, int], float] = defaultdict(float)
        any_round = False
        for (lp, lc, lstar), prob in states.items():
            if lc < 1:
                nxt[(lp, lc, lstar)] += prob
                continue
            any_round = True
            active_prob = (1.0 - p_flip) ** 16 if lp >= l_true else 0.0
            lc_next = lc // 2
            if active_prob > 0:
                nxt[(lp - lc_next, lc_next, lp)] += prob * active_prob
            if active_prob < 1:
                nxt[(lp + lc_next, lc_next, lstar)] += prob * (1.0 - active_prob)
        states = dict(nxt)
        if not any_round:
            break
    exact = sum(prob for (_, _, ls), prob in states.items() if ls == l_true)
    mean_error = sum(prob * (ls - l_true) for (_, _, ls), prob in states.items())
    mean_cov = sum(prob * 2 ** (l_true - ls) for (_, _, ls), prob in states.items())
    return {
        "q_pct": (1.0 - (1.0 - p_flip) ** 16) * 100.0,
        "exact_boundary_pct": exact * 100.0,
        "mean_length_error_bits": mean_error,
        "mean_coverage_pct": mean_cov * 100.0,
    }


def monte_carlo_statistics(
    p_flip: float,
    trials: int,
    seed: int = 0,
    l_bgp: int = 48,
    l_pred: int = 64,
    l_true: int = 60,
) -> dict:
    """Monte Carlo replay using the same exact-correctness event model."""
    rng = random.Random(seed)
    exact_n = 0
    error_sum = 0
    cov_sum = 0.0
    for _ in range(trials):
        lstar = l_pred
        lc = (l_pred - l_bgp) // 2
        lp = l_pred - lc
        while lc >= 1:
            if lp >= l_true:
                active = all(rng.random() >= p_flip for _ in range(16))
            else:
                active = False
            lc //= 2
            if active:
                lstar = lp
                lp -= lc
            else:
                lp += lc
        if lstar == l_true:
            exact_n += 1
        error_sum += lstar - l_true
        cov_sum += 2 ** (l_true - lstar)
    return {
        "exact_boundary_pct": exact_n * 100.0 / trials,
        "mean_length_error_bits": error_sum / trials,
        "mean_coverage_pct": cov_sum * 100.0 / trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="Optional CSV output path")
    parser.add_argument("--monte-carlo-trials", type=int, default=0, help="If >0, also run Monte Carlo replay")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    p_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    header = [
        "p_flip_pct",
        "q_formula_pct",
        "exact_boundary_pct",
        "mean_length_error_bits",
        "mean_coverage_pct",
    ]
    rows = []
    for p_pct in p_values:
        stats = exact_statistics(p_pct / 100.0)
        rows.append(
            [
                f"{p_pct:g}",
                f"{stats['q_pct']:.4f}",
                f"{stats['exact_boundary_pct']:.4f}",
                f"{stats['mean_length_error_bits']:.4f}",
                f"{stats['mean_coverage_pct']:.4f}",
            ]
        )
        print(
            f"p_flip={p_pct:g}% q={stats['q_pct']:.2f}% "
            f"exact={stats['exact_boundary_pct']:.2f}% "
            f"length_error={stats['mean_length_error_bits']:+.3f} bit "
            f"coverage={stats['mean_coverage_pct']:.2f}%"
        )
        if args.monte_carlo_trials > 0:
            mc = monte_carlo_statistics(p_pct / 100.0, args.monte_carlo_trials, seed=args.seed)
            print(
                f"  MC({args.monte_carlo_trials}, seed={args.seed}): "
                f"exact={mc['exact_boundary_pct']:.2f}% "
                f"length_error={mc['mean_length_error_bits']:+.3f} bit "
                f"coverage={mc['mean_coverage_pct']:.2f}%"
            )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        print("WROTE", args.output)


if __name__ == "__main__":
    main()
