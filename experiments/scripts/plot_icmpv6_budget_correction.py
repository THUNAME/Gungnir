#!/usr/bin/env python3
"""Reproduce the ICMPv6 Top-p x granularity-correction coverage figure from experiments/data."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, MaxNLocator, NullLocator

EXP = Path(__file__).resolve().parents[1]
DATA = EXP / "data" / "icmpv6_top_p_metrics.csv"

TOP_P = [0.80, 0.85, 0.90, 0.95]
COLORS = ["#6d28d9", "#2563eb", "#0891b2", "#15803d"]
NUM_CONTEXTS = 270262
BUDGET_CAPS = [b * NUM_CONTEXTS / 1e6 for b in (10, 30, 50)]


def load_series(path: Path) -> dict[str, dict[str, dict[str, list]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    data: dict[str, dict[str, dict[str, list]]] = {}
    for pval in TOP_P:
        tag = f"{pval:.2f}"
        data[tag] = {}
        for arm in ("with_correction", "without_correction"):
            arm_rows = sorted(
                (r for r in rows if r["top_p"] == tag and r["correction_arm"] == arm),
                key=lambda r: int(r["budget_per_bgp"]),
            )
            data[tag][arm] = {
                "x": [float(r["nominal_16pack_units"]) / 1e6 for r in arm_rows],
                "as": [int(r["as"]) for r in arm_rows],
                "routing": [int(r["routing"]) for r in arm_rows],
                "space": [int(r["space"]) for r in arm_rows],
            }
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=EXP / "figures")
    args = parser.parse_args()

    data = load_series(args.input)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 6.0,
        "axes.titlesize": 7.0,
        "axes.labelsize": 6.5,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 1.96))
    fig.subplots_adjust(left=0.06, right=0.992, top=0.82, bottom=0.18, wspace=0.28)

    specs = [
        ("as", r"$\mathrm{Cov}_{\mathrm{AS}}$", False),
        ("routing", r"$\mathrm{Cov}_{\mathrm{Routing}}$", False),
        ("space", r"$\mathrm{Cov}_{\mathrm{Space}}$", True),
    ]
    for panel_idx, (ax, (key, title, log_y)) in enumerate(zip(axes, specs)):
        for cap, budget in zip(BUDGET_CAPS, (10, 30, 50)):
            ax.axvline(cap, color="#555555", linestyle=":", linewidth=0.8, alpha=0.65, zorder=1)
            ax.text(cap * 0.97, 0.965, f"B={budget}", transform=ax.get_xaxis_transform(),
                    ha="right", va="top", fontsize=4.8, color="#555555",
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.75))
        for pval, color in zip(TOP_P, COLORS):
            tag = f"{pval:.2f}"
            removed = data[tag]["without_correction"]
            ax.plot(removed["x"], removed[key], color=color, marker="s", markersize=3.4,
                    linestyle="--", linewidth=0.8, markerfacecolor="white",
                    markeredgewidth=0.8, alpha=0.85, zorder=2)
        for pval, color in zip(TOP_P, COLORS):
            tag = f"{pval:.2f}"
            corr = data[tag]["with_correction"]
            ax.plot(corr["x"], corr[key], color=color, marker="o", markersize=3.5,
                    linestyle="-", linewidth=0.95, markerfacecolor=color,
                    markeredgecolor="white", markeredgewidth=0.4, zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(1.85, 24.0)
        ax.set_xticks([2, 5, 10, 20])
        ax.set_xticklabels(["2", "5", "10", "20"])
        ax.xaxis.set_minor_locator(NullLocator())
        if panel_idx == 1:
            ax.set_xlabel(r"$10^6$ 16-packet budget units", labelpad=0.8)
        ax.set_title(title, pad=2.2)
        ax.grid(alpha=0.22, linestyle="--", linewidth=0.4)
        ax.tick_params(pad=1.2)
        if panel_idx == 2:
            ax.annotate(
                "", xy=(0.70, 0.36), xytext=(0.92, 0.10),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9,
                                mutation_scale=6, shrinkA=0, shrinkB=0),
                zorder=6,
            )
            ax.text(0.66, 0.26, "Better", transform=ax.transAxes,
                    ha="right", va="center", fontsize=5.4, color="black", zorder=6)
        if log_y:
            ax.set_yscale("log")
            ax.set_ylim(5e29, 3e31)
            ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=4))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
            ax.yaxis.set_minor_locator(NullLocator())
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            if key == "as":
                ax.set_ylim(0, 330)
            elif key == "routing":
                ax.set_ylim(0, 2900)

    p_handles = [
        Line2D([0], [0], color=color, marker="o", markersize=4.0, linewidth=1.15,
               markerfacecolor=color, label=f"Top-p={pval:.2f}")
        for pval, color in zip(TOP_P, COLORS)
    ]
    style_handles = [
        Line2D([0], [0], color="#333333", marker="o", markersize=3.8, linewidth=0.95,
               markerfacecolor="#333333", label="w/ correction"),
        Line2D([0], [0], color="#333333", marker="s", markersize=3.5, linewidth=0.8,
               linestyle="--", markerfacecolor="white", markeredgewidth=0.8, label="w/o correction"),
    ]
    fig.legend(handles=p_handles + style_handles, loc="upper center", bbox_to_anchor=(0.5, 0.998),
               ncol=6, frameon=False, fontsize=5.9, handlelength=1.4, columnspacing=1.0,
               handletextpad=0.35)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = args.output_dir / "icmpv6_budget_correction.pdf"
    png_path = args.output_dir / "icmpv6_budget_correction.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.015)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print("WROTE", pdf_path)
    print("WROTE", png_path)


if __name__ == "__main__":
    main()
