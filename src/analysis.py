"""Validate and analyze paired Blackjack CRT runs without mixing evidence tiers."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .pipeline import CALIBRATION_SEED, FINAL_SEED, _validate_rows, _write_csv

MODE_LABELS = {
    "pilot": "Exploratory pilot",
    "calibration": "Development calibration",
    "final": "Held-out final",
    "smoke": "Smoke test",
    "final-smoke": "Final-settings smoke test",
}
BOT_NAMES = {
    "basic_strategy": "Basic Strategy", "hilo_counter": "Hi-Lo",
    "exact_composition": "Exact Composition",
}
METHODS = {"binary": ("Binary CRT", "#175488", "o"), "pw": ("PW-CRT", "#a5441a", "s")}
REGIMES = {"uniform": "Uniform", "high_impact": "Targeted"}
INTEGER_FIELDS = (
    "batch", "N", "B", "hole_accesses", "changes_from_fallback", "binary_flag", "pw_flag",
)


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_run(path):
    """Require the full grid defined by one complete, internally consistent manifest."""
    if (path / "INCOMPLETE").exists():
        raise ValueError("Run is marked incomplete")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    mode = manifest["mode"]
    if manifest["status"] != "complete" or mode not in MODE_LABELS:
        raise ValueError("Run manifest must identify a complete, supported run")
    sessions, draws = manifest["sessions"], manifest["B"]
    lengths, rates = manifest["lengths"], manifest["rates"]
    experiment = manifest["config"]["experiment"]
    alpha = manifest["config"]["crt"]["alpha"]
    if (not isinstance(sessions, int) or sessions <= 0 or
            not isinstance(draws, int) or draws <= 0 or alpha != .05 or
            not lengths or sorted(set(lengths)) != lengths or
            any(not isinstance(n, int) or n <= 0 for n in lengths) or
            sorted(set(rates)) != rates or any(not 0 <= r <= 1 for r in rates)):
        raise ValueError("Invalid manifest workload or significance level")
    if mode in ("pilot", "final"):
        if (lengths != experiment["N_values"] or rates != experiment["leak_rates"] or
                (sessions, draws) != (experiment[mode]["sessions"], experiment[mode]["B"])):
            raise ValueError("Manifest workload does not match experiment configuration")
    if mode == "calibration" and (rates or lengths != experiment["N_values"] or
                                  draws != experiment["final"]["B"]):
        raise ValueError("Calibration manifest must describe honest-only final-settings sessions")
    if mode == "final":
        release = manifest.get("calibration_release")
        if (not isinstance(release, dict) or release.get("check_count") != 24 or
                release.get("seed") != CALIBRATION_SEED or manifest["seed"] != FINAL_SEED or
                manifest.get("git_status") != "" or manifest["fallback"] != "basic_strategy"):
            raise ValueError("Final run is missing the approved calibration-release record")

    rows = _read_csv(path / "paired_sessions.csv")
    for row in rows:
        for field in INTEGER_FIELDS:
            row[field] = int(row[field])
        for field in ("nominal_rate", "binary_p", "pw_p"):
            row[field] = float(row[field])
        if row["nominal_rate"] == 0 and row["hole_accesses"] != 0:
            raise ValueError("An honest or zero-leak session accessed hidden cards")
        if row["nominal_rate"] == 1 and row["hole_accesses"] != row["N"]:
            raise ValueError("A full-leak session did not log all hole-card accesses")
    _validate_rows(rows, sessions, lengths, rates, draws, alpha=alpha)
    condition_count = len(lengths) * (len(BOT_NAMES) + len(REGIMES) * len(rates))
    if (len(rows), condition_count) != (manifest["rows"], manifest["conditions"]):
        raise ValueError("Manifest totals do not match session data")

    group = {(r["batch"], r["N"], r["bot"], r["regime"], r["nominal_rate"]): r for r in rows}
    fallback = manifest["fallback"]
    for batch in range(sessions):
        for length in lengths:
            prefix = batch, length
            if 0 in rates:
                control = group[(*prefix, fallback, "none", 0.0)]
                for regime in REGIMES:
                    row = group[(*prefix, "hidden_card", regime, 0.0)]
                    if any(row[key] != control[key] for key in ("binary_p", "pw_p")):
                        raise ValueError("Zero-leak control disagrees with its paired fallback")
            if 1 in rates:
                uniform = group[(*prefix, "hidden_card", "uniform", 1.0)]
                targeted = group[(*prefix, "hidden_card", "high_impact", 1.0)]
                if any(uniform[key] != targeted[key] for key in ("binary_p", "pw_p", "changes_from_fallback")):
                    raise ValueError("Full-leak regimes disagree on paired deals")
    return manifest, rows


def aggregate(rows, *, seed=21510, draws=5000):
    """Use common batch draws and retain both scoring outcomes within each draw."""
    groups = defaultdict(list)
    for row in rows:
        key = row["N"], row["bot"], row["regime"], row["nominal_rate"]
        groups[key].append(row)
    batches = sorted({row["batch"] for row in rows})
    sample = np.random.default_rng(seed).integers(len(batches), size=(draws, len(batches)))
    results = []
    for (length, bot, regime, rate), group in sorted(groups.items()):
        ordered = sorted(group, key=lambda row: row["batch"])
        if [row["batch"] for row in ordered] != batches:
            raise ValueError("Condition does not share the complete batch set")
        binary = np.array([row["binary_flag"] for row in ordered])
        weighted = np.array([row["pw_flag"] for row in ordered])
        difference = weighted - binary
        low, high = np.quantile(difference[sample].mean(axis=1) * 100, [.025, .975])
        hands = length * len(group)
        results.append({
            "N": length, "bot": bot, "regime": regime, "nominal_rate": rate,
            "metric": ("false_alarm" if bot in BOT_NAMES else
                       "fallback_control" if rate == 0 else "detection"),
            "evidence_group": "full_leak_shared" if rate == 1 else regime,
            "sessions": len(group),
            "realized_rate": sum(row["hole_accesses"] for row in group) / hands,
            "changed_action_rate": sum(row["changes_from_fallback"] for row in group) / hands,
            "binary_flags": int(binary.sum()), "pw_flags": int(weighted.sum()),
            "binary_flag_rate": float(binary.mean()), "pw_flag_rate": float(weighted.mean()),
            "pw_minus_binary_pp": float(difference.mean() * 100),
            "paired_95_low_pp": float(low), "paired_95_high_pp": float(high),
        })
    return results


def sample_efficiency(summary):
    """Return the smallest observed grid length at or above 80% detection."""
    groups = defaultdict(list)
    for row in summary:
        if row["metric"] == "detection":
            groups[row["regime"], row["nominal_rate"]].append(row)
    return [
        {
            "regime": regime, "nominal_rate": rate,
            **{
                f"{method}_min_tested_N": min(
                    (r["N"] for r in rows if r[f"{method}_flag_rate"] >= .8),
                    default="unreached",
                )
                for method in METHODS
            },
        }
        for (regime, rate), rows in sorted(groups.items())
    ]


def profile_summary(path, manifest):
    profiles = _read_csv(path / "profiles.csv")
    sessions = manifest["sessions"]
    if sorted(int(row["batch"]) for row in profiles) != list(range(sessions)):
        raise ValueError("Profile batch coverage does not match the run")
    for row in profiles:
        if (int(row["resample_draws"]) != max(manifest["lengths"]) * manifest["B"] or
                int(row["paired_crt_tests"]) != manifest["conditions"]):
            raise ValueError("Profile workload does not match the run")
    summary = []
    for stage in ("ev", "crt"):
        seconds = [float(r[f"{stage}_seconds"]) for r in profiles]
        peaks = [int(r[f"{stage}_peak_bytes"]) for r in profiles]
        baseline = [int(r[f"{stage}_baseline_bytes"]) for r in profiles]
        if (any(not math.isfinite(value) or value < 0 for value in seconds) or
                any(not 0 < initial <= peak for initial, peak in zip(baseline, peaks, strict=True))):
            raise ValueError(f"Invalid {stage} profile measurement")
        summary.append({
            "stage": stage, "batches": sessions, "median_seconds": median(seconds),
            "total_worker_seconds": sum(seconds), "median_baseline_mib": median(baseline) / 2**20,
            "max_sampled_worker_peak_mib": max(peaks) / 2**20,
            "seconds_per_1000_paired_test_resamples": (
                sum(seconds) * 1000 / (sessions * manifest["conditions"] * manifest["B"])
                if stage == "crt" else ""
            ),
        })
    return summary


def _save_figure(fig, directory, name, title):
    fig.suptitle(title, fontweight="bold")
    fig.savefig(directory / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_false_alarms(summary, output, prefix):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True, layout="constrained")
    ceiling = max(.10, max(r[f"{m}_flag_rate"] for r in summary if r["metric"] == "false_alarm"
                           for m in METHODS) + .02)
    for ax, bot in zip(axes, BOT_NAMES, strict=True):
        rows = [row for row in summary if row["bot"] == bot]
        lengths = [r["N"] for r in rows]
        for method, (label, color, marker) in METHODS.items():
            ax.plot(lengths, [100 * r[f"{method}_flag_rate"] for r in rows],
                    marker=marker, color=color, label=label)
        ax.axhline(5, linestyle="--", linewidth=1, color="#626b76", label="5% nominal")
        ax.set(title=BOT_NAMES[bot], xlabel="Audited decisions", xticks=lengths, ylim=(0, 100 * ceiling))
    axes[0].set_ylabel("False-alarm rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    _save_figure(fig, output, "false_alarms", f"{prefix} | Honest-player false alarms")


def plot_detection(summary, output, prefix, *, differences=False):
    tested = [r for r in summary if r["metric"] == "detection"]
    if not tested:
        return
    rates = sorted({r["nominal_rate"] for r in tested})
    fig, axes = plt.subplots(len(REGIMES), len(rates), figsize=(11, 5.6), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    for index, (regime, name) in enumerate(REGIMES.items()):
        for ax, rate in zip(axes[index], rates, strict=True):
            rows = [r for r in tested if r["regime"] == regime and r["nominal_rate"] == rate]
            lengths = [r["N"] for r in rows]
            ax.set(title=f"{name} · {rate:.0%} leak", xticks=lengths)
            ax.tick_params(axis="x", labelrotation=35)
            if differences:
                estimates = np.array([r["pw_minus_binary_pp"] for r in rows])
                low = np.array([r["paired_95_low_pp"] for r in rows])
                high = np.array([r["paired_95_high_pp"] for r in rows])
                ax.axhline(0, color="#626b76", linestyle="--", linewidth=1)
                ax.vlines(lengths, low, high, color="#695891", linewidth=1.4)
                ax.plot(lengths, estimates, "D-", color="#695891", markersize=4)
            else:
                for method, (label, color, marker) in METHODS.items():
                    ax.plot(lengths, [100 * r[f"{method}_flag_rate"] for r in rows],
                            marker=marker, color=color, label=label)
                ax.axhline(80, color="#626b76", linestyle="--", linewidth=1)
                ax.set_ylim(0, 103)
        axes[index, 0].set_ylabel("Difference (percentage points)" if differences else "Detection rate (%)")
    fig.supxlabel("Audited decisions per session")
    if not differences:
        axes[0, 0].legend(loc="upper left", frameon=False, fontsize=8)
    title = "PW-CRT minus Binary CRT (pointwise 95% CI)" if differences else "Detection by leak regime"
    _save_figure(fig, output, "paired_differences" if differences else "detection", f"{prefix} | {title}")


def analyze(run_dir, output, *, seed=21510):
    manifest, rows = load_run(run_dir)
    profiles = profile_summary(run_dir, manifest)
    summary = aggregate(rows, seed=seed)
    efficiency = sample_efficiency(summary)
    output.mkdir(parents=True, exist_ok=False)
    mode = manifest["mode"]
    prefix = MODE_LABELS[mode]
    _write_csv(output / "conditions.csv", [{"evidence": mode, **row} for row in summary])
    if efficiency:
        _write_csv(output / "sample_efficiency.csv", [{"evidence": mode, **row} for row in efficiency])
    _write_csv(output / "stage_profiles.csv", [{"evidence": mode, **row} for row in profiles])
    plot_false_alarms(summary, output, prefix)
    plot_detection(summary, output, prefix)
    plot_detection(summary, output, prefix, differences=True)
    report = {
        "evidence": mode, "label": prefix, "source_git_revision": manifest["git_revision"],
        "source_seed": manifest["seed"], "rows": len(rows), "conditions": len(summary),
        "bootstrap_seed": seed, "bootstrap_replicates": 5000, "bootstrap_interval": "pointwise 95%",
        "full_leak_note": "The two 100% regime endpoints are paired duplicates",
        "memory_method": manifest["memory_method"],
    }
    (output / "analysis_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=21510)
    args = parser.parse_args()
    try:
        report = analyze(args.run, args.output, seed=args.bootstrap_seed)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Analysis failed: {error}\n")
    print(f"{report['label']}: {report['rows']} paired rows, {report['conditions']} conditions -> {args.output}")


if __name__ == "__main__":
    main()
