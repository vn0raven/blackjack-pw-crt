"""Generate publication-grade PNG/PDF figures from held-out final results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "docs" / "hybrid-stealth-final-conditions.csv"
DEFAULT_OUTPUT = ROOT / "results" / "phase10-final-figures"

METHODS = [
    ("binary", "Binary CRT", "#175488", "o", "-"),
    ("pw", "Original PW-CRT", "#7f8c8d", "^", ":"),
    ("filtered", "Filtered PW-CRT", "#d97706", "D", "--"),
    ("hybrid", "Exact Hybrid CRT", "#a5441a", "s", "-"),
]

HONEST_BOTS = [
    ("basic_strategy", "Basic Strategy"),
    ("hilo_counter", "Hi-Lo Counter"),
    ("exact_composition", "Exact Composition"),
]


def load_conditions(csv_path: Path) -> list[dict]:
    """Load condition rows from hybrid-stealth-final-conditions.csv."""
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["N"] = int(row["N"])
        row["param"] = float(row["param"])
        row["sessions"] = int(row["sessions"])
        for key in (
            "binary_pct",
            "pw_pct",
            "filtered_pct",
            "norm_pw_pct",
            "hybrid_pct",
            "hybrid_minus_binary_pp",
            "hybrid_minus_binary_low_pp",
            "hybrid_minus_binary_high_pp",
        ):
            row[key] = float(row[key])
    return rows


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_honest_false_alarms(rows: list[dict], out_dir: Path) -> None:
    """Plot honest-player false-alarm rates across all 3 honest bots and N."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True, layout="constrained")
    for ax, (bot_key, title) in zip(axes, HONEST_BOTS, strict=True):
        subset = sorted(
            [r for r in rows if r["bot"] == bot_key],
            key=lambda r: r["N"],
        )
        lengths = [r["N"] for r in subset]
        for key, label, color, marker, ls in METHODS:
            ax.plot(
                lengths,
                [r[f"{key}_pct"] for r in subset],
                marker=marker,
                linestyle=ls,
                color=color,
                linewidth=1.8,
                markersize=5,
                label=label,
            )
        ax.axhline(5.0, linestyle="--", linewidth=1.1, color="#525866", label="5% nominal")
        ax.set(
            title=title,
            xlabel="Audited decisions (N)",
            xticks=lengths,
            ylim=(0, 8.5),
        )
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    axes[0].set_ylabel("False-alarm rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False, fontsize=8.5)
    fig.suptitle(
        "Held-out seed 907303 (500 sessions, B = 1,999) | Honest-player false-alarm rates",
        fontweight="bold",
        fontsize=11,
    )
    _save_fig(fig, out_dir, "fig1_honest_false_alarms")


def _panel_specs() -> list[list[tuple[str, str, float, str]]]:
    return [
        [
            ("hidden_card", "uniform", 0.1, "Uniform · 10% leak"),
            ("hidden_card", "uniform", 0.25, "Uniform · 25% leak"),
            ("hidden_card", "uniform", 0.5, "Uniform · 50% leak"),
            ("hidden_card", "uniform", 1.0, "Uniform · 100% leak"),
        ],
        [
            ("hidden_card", "high_impact", 0.1, "Targeted · 10% leak"),
            ("hidden_card", "high_impact", 0.25, "Targeted · 25% leak"),
            ("hidden_card", "high_impact", 0.5, "Targeted · 50% leak"),
            ("hidden_card", "high_impact", 1.0, "Targeted · 100% leak"),
        ],
        [
            ("stealth_threshold", "delta_0.15", 0.15, "Stealth · δ = 0.15"),
            ("stealth_threshold", "delta_0.25", 0.25, "Stealth · δ = 0.25"),
            ("stealth_threshold", "delta_0.35", 0.35, "Stealth · δ = 0.35"),
            ("stealth_threshold", "delta_0.5", 0.5, "Stealth · δ = 0.50"),
        ],
    ]


def plot_detection_power(rows: list[dict], out_dir: Path) -> None:
    """Plot detection power across Uniform, Targeted, and Stealth regimes."""
    grid = _panel_specs()
    fig, axes = plt.subplots(
        3, 4, figsize=(10.5, 6.2), sharex=True, sharey=True, layout="constrained"
    )
    for r_idx, row_specs in enumerate(grid):
        for c_idx, (bot, regime, param, title) in enumerate(row_specs):
            ax = axes[r_idx, c_idx]
            subset = sorted(
                [
                    r
                    for r in rows
                    if r["bot"] == bot and r["regime"] == regime and r["param"] == param
                ],
                key=lambda r: r["N"],
            )
            lengths = [r["N"] for r in subset]
            for key, label, color, marker, ls in METHODS:
                ax.plot(
                    lengths,
                    [r[f"{key}_pct"] for r in subset],
                    marker=marker,
                    linestyle=ls,
                    color=color,
                    linewidth=1.8,
                    markersize=4.8,
                    label=label,
                )
            ax.axhline(80.0, linestyle="--", linewidth=1.1, color="#525866", label="80% target")
            ax.set_title(title, fontsize=10.5, fontweight="semibold")
            ax.set(xticks=lengths, ylim=(0, 104))
            ax.tick_params(axis="x", labelrotation=30, labelsize=9.5)
            ax.tick_params(axis="y", labelsize=9.5)
            ax.grid(axis="y", linestyle=":", alpha=0.4)
        axes[r_idx, 0].set_ylabel("Detection rate (%)", fontsize=10.5)
    for c_idx in range(4):
        axes[-1, c_idx].set_xlabel("Audited decisions (N)", fontsize=10.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False, fontsize=10)
    fig.suptitle(
        "Held-out seed 907303 (500 sessions, B = 1,999) | Detection power by cheating regime",
        fontweight="bold",
        fontsize=12,
    )
    _save_fig(fig, out_dir, "fig2_detection_power")


def plot_paired_differences(rows: list[dict], out_dir: Path) -> None:
    """Plot paired Exact Hybrid minus Binary CRT differences with 95% bootstrap CIs."""
    grid = _panel_specs()
    fig, axes = plt.subplots(
        3, 4, figsize=(10.5, 6.0), sharex=True, sharey=True, layout="constrained"
    )
    for r_idx, row_specs in enumerate(grid):
        for c_idx, (bot, regime, param, title) in enumerate(row_specs):
            ax = axes[r_idx, c_idx]
            subset = sorted(
                [
                    r
                    for r in rows
                    if r["bot"] == bot and r["regime"] == regime and r["param"] == param
                ],
                key=lambda r: r["N"],
            )
            lengths = [r["N"] for r in subset]
            est = np.array([r["hybrid_minus_binary_pp"] for r in subset])
            low = np.array([r["hybrid_minus_binary_low_pp"] for r in subset])
            high = np.array([r["hybrid_minus_binary_high_pp"] for r in subset])
            ax.axhline(0.0, linestyle="--", linewidth=1.1, color="#525866")
            ax.vlines(lengths, low, high, color="#695891", linewidth=1.8)
            ax.plot(lengths, est, "D-", color="#695891", markersize=4.8, linewidth=1.8)
            ax.set_title(title, fontsize=10.5, fontweight="semibold")
            ax.set(xticks=lengths, ylim=(-6, 22))
            ax.tick_params(axis="x", labelrotation=30, labelsize=9.5)
            ax.tick_params(axis="y", labelsize=9.5)
            ax.grid(axis="y", linestyle=":", alpha=0.4)
        axes[r_idx, 0].set_ylabel("Hybrid − Binary (pp)", fontsize=10.5)
    fig.supxlabel("Audited decisions per session (N)", fontsize=10.5)
    fig.suptitle(
        "Held-out seed 907303 | Paired Exact Hybrid minus Binary CRT (pointwise 95% CI)",
        fontweight="bold",
        fontsize=12,
    )
    _save_fig(fig, out_dir, "fig3_paired_differences")


def generate_all(csv_path: Path, out_dir: Path) -> None:
    """Load held-out conditions CSV and write all three figure pairs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_conditions(csv_path)
    plot_honest_false_alarms(rows, out_dir)
    plot_detection_power(rows, out_dir)
    plot_paired_differences(rows, out_dir)
    print(f"Generated 3 figure pairs in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    generate_all(args.input, args.output)


if __name__ == "__main__":
    main()
