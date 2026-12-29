#!/usr/bin/env python3
"""Reproduce the per-protocol overview figures (Gungnir vs Luori vs MAPD) from experiments/data."""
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
DATA = EXP / "data" / "multiprotocol_results.csv"

GUNGNIR_COLOR = "#1d4ed8"
LUORI_COLOR = "#d97706"
MAPD_COLOR = "#b91c1c"

PROTOCOLS = [
    ("ICMPv6", "icmpv6"),
    ("TCP22", "tcp22"),
    ("TCP80", "tcp80"),
    ("TCP443", "tcp443"),
]

METRIC_SPECS = [
    ("as", r"$\mathrm{Cov}_{\mathrm{AS}}$"),
    ("routing", r"$\mathrm{Cov}_{\mathrm{Routing}}$"),
    ("space", r"$\mathrm{Cov}_{\mathrm{Space}}$"),
]


def load_series(path: Path) -> dict[str, dict[str, dict[str, list]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result: dict[str, dict[str, dict[str, list]]] = {}
    for proto, _slug in PROTOCOLS:
        result[proto] = {}
        for method in ("Gungnir", "Luori", "MAPD"):
            method_rows = sorted(
                (r for r in rows if r["protocol"] == proto and r["method"] == method),
                key=lambda r: int(r["budget_per_bgp"]),
            )
            result[proto][method] = {
                "x": [float(r["figure_x_16pack_units"]) / 1e6 for r in method_rows],
                "as": [int(r["as"]) for r in method_rows],
                "routing": [int(r["routing"]) for r in method_rows],
                "space": [int(r["space"]) for r in method_rows],
            }
    return result


def plot_protocol(data: dict, proto: str, slug: str, output_dir: Path, write_legend: bool = False) -> None:
    g = data[proto]["Gungnir"]
    l = data[proto]["Luori"]
    m = data[proto]["MAPD"]
    series = [
        ("Gungnir", GUNGNIR_COLOR, "o", "-", g, 3.9, 1.0),
        ("Luori", LUORI_COLOR, "s", "--", l, 3.5, 0.9),
        ("MAPD", MAPD_COLOR, "*", ":", m, 5.5, 0.9),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 5.8,
        "axes.titlesize": 6.6,
        "axes.labelsize": 6.1,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.5,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "lines.linewidth": 0.9,
    })
    fig, axes = plt.subplots(1, 3, figsize=(3.75, 1.38))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.84, bottom=0.19, wspace=0.28)

    for panel_idx, (ax, (key, title)) in enumerate(zip(axes, METRIC_SPECS)):
        for label, color, marker, ls, sdata, ms, lw in series:
            if label == "Luori":
                ax.plot(sdata["x"], sdata[key], color=color, marker=marker, markersize=ms,
                        linestyle=ls, linewidth=lw, markerfacecolor="white",
                        markeredgewidth=0.65, alpha=0.85, zorder=3)
            elif label == "MAPD":
                ax.plot(sdata["x"], sdata[key], color=color, marker=marker, markersize=ms,
                        linestyle=ls, linewidth=lw, zorder=4)
            else:
                ax.plot(sdata["x"], sdata[key], color=color, marker=marker, markersize=ms,
                        linestyle=ls, linewidth=lw, markerfacecolor=color,
                        markeredgecolor="white", markeredgewidth=0.45, zorder=5)
        ax.set_xscale("log")
        ax.set_xlim(1.85, 24.0)
        ax.set_xticks([2, 5, 10, 20])
        ax.set_xticklabels(["2", "5", "10", "20"])
        if panel_idx == 1:
            ax.set_xlabel(r"$10^6$ units", labelpad=0.8)
        ax.set_title(title, pad=2.0)
        ax.grid(alpha=0.22, linestyle="--", linewidth=0.35)
        ax.tick_params(pad=1.2)
        if key == "space":
            ymax = max(ax.get_ylim()[1], 1.0)
            ax.set_ylim(-0.15 * ymax, 1.05 * ymax)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
            ticks = [t for t in MaxNLocator(nbins=4).tick_values(0, ymax) if 0 <= t <= 1.05 * ymax]
            if not ticks or ticks[0] != 0:
                ticks = [0.0] + ticks
            ax.set_yticks(ticks)
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.set_ylim(bottom=0)
        if slug == "icmpv6" and panel_idx == 2:
            ax.annotate(
                "", xy=(0.70, 0.36), xytext=(0.92, 0.10),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.75,
                                mutation_scale=5, shrinkA=0, shrinkB=0),
                zorder=6,
            )
            ax.text(0.66, 0.26, "Better", transform=ax.transAxes,
                    ha="right", va="center", fontsize=4.8, color="black", zorder=6)

    pdf_path = output_dir / f"{slug}_overview_compact.pdf"
    png_path = output_dir / f"{slug}_overview_compact.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.015)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print("WROTE", pdf_path)

    if write_legend:
        handles = [
            Line2D([0], [0], color=GUNGNIR_COLOR, marker="o", markersize=4.6, linewidth=1.0,
                   markerfacecolor=GUNGNIR_COLOR, markeredgecolor="white", markeredgewidth=0.45, label="Gungnir"),
            Line2D([0], [0], color=LUORI_COLOR, marker="s", markersize=4.0, linewidth=0.9, linestyle="--",
                   markerfacecolor="white", markeredgewidth=0.6, alpha=0.85, label="Luori"),
            Line2D([0], [0], color=MAPD_COLOR, marker="*", markersize=5.8, linewidth=0.9, linestyle=":",
                   label="MAPD"),
        ]
        fig_leg = plt.figure(figsize=(2.5, 0.22))
        fig_leg.legend(handles=handles, loc="center", ncol=3, frameon=False, fontsize=6.2,
                       handlelength=1.5, handletextpad=0.35, columnspacing=1.1, borderaxespad=0.0)
        leg_pdf = output_dir / "multiprotocol_overview_legend.pdf"
        leg_png = output_dir / "multiprotocol_overview_legend.png"
        fig_leg.savefig(leg_pdf, dpi=300, bbox_inches="tight", pad_inches=0.03)
        fig_leg.savefig(leg_png, dpi=180, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig_leg)
        print("WROTE", leg_pdf)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=EXP / "figures")
    args = parser.parse_args()

    data = load_series(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for idx, (proto, slug) in enumerate(PROTOCOLS):
        plot_protocol(data, proto, slug, args.output_dir, write_legend=(idx == 0))


if __name__ == "__main__":
    main()
