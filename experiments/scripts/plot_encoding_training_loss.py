#!/usr/bin/env python3
"""Reproduce the binary/base4/base16 tokenization training-loss figure from experiments/data.

Note: the paper's positional-encoding experiment (w/o PE, Rotary PE, Sinusoidal PE;
fig/loss_curves.pdf) is a separate legacy experiment whose source histories were not
found in the workspace.  This script covers the tokenization comparison run.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path(__file__).resolve().parents[1]
DATA = EXP / "data" / "encoding_training_history.csv"

SERIES = [
    ("base16_loss", "#1F5FBF", "Base16 (4 bits/token, vocab 16)"),
    ("base4_loss", "#E07B18", "Base4 (2 bits/token, vocab 4)"),
    ("binary_loss", "#8A8F98", "Binary (1 bit/token, vocab 2)"),
]


def load_history(path: Path) -> tuple[list[int], dict[str, list[float]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(r["epoch"]) for r in rows]
    loss = {key: [float(r[key]) for r in rows] for key, _, _ in SERIES}
    return epochs, loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=EXP / "figures")
    args = parser.parse_args()

    epochs, losses = load_history(args.input)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 16.5,
        "axes.titlesize": 19.5,
        "axes.labelsize": 17.5,
        "xtick.labelsize": 15.5,
        "ytick.labelsize": 15.5,
        "legend.fontsize": 15.0,
    })
    fig, ax = plt.subplots(figsize=(12.5, 7.6))
    top = 0.0
    summary_lines = []
    for key, color, label in SERIES:
        values = losses[key]
        top = max(top, values[0])
        ax.plot(epochs, values, color=color, linewidth=3.0, label=label, zorder=3)
        min_idx = min(range(len(values)), key=values.__getitem__)
        ax.scatter([epochs[-1]], [values[-1]], color=color, s=95, zorder=5,
                   edgecolor="white", linewidth=1.5)
        ax.annotate(
            f"{values[-1]:.3f}", (epochs[-1], values[-1]),
            textcoords="offset points", xytext=(8, 6 if key != "base4_loss" else -18),
            fontsize=14.5, color=color, fontweight="bold",
        )
        summary_lines.append(
            f"{key.replace('_loss', '')}: epoch1={values[0]:.4f} epoch50={values[-1]:.4f} "
            f"min={values[min_idx]:.4f} (epoch {epochs[min_idx]})"
        )

    ax.set_xlim(1, 55)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    ax.set_ylim(0, top * 1.10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss (cross-entropy, nats/token)")
    ax.set_title(
        "Training Loss of Binary / Base4 / Base16 Tokenization\n"
        "(same 261,943-sample dataset, 50 epochs, 2-GPU DDP, batch 256 x accum 2, lr 3e-4, RoPE)",
        pad=12,
    )
    ax.grid(alpha=0.28, linestyle="--")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    fig.text(
        0.5, 0.022,
        "Per-token losses are not directly comparable across tokenizations: "
        "binary produces ~2x tokens per base4 symbol and ~4x per base16 nibble.\n"
        + "   |   ".join(summary_lines),
        ha="center", va="bottom", fontsize=12.5, color="#374151",
    )
    fig.subplots_adjust(left=0.085, right=0.975, top=0.86, bottom=0.185)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = args.output_dir / "encoding_training_loss.pdf"
    png_path = args.output_dir / "encoding_training_loss.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", pdf_path)
    print("WROTE", png_path)


if __name__ == "__main__":
    main()
