"""Development-only comparison of Binary CRT, PW-CRT and filtered PW-CRT."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from .crt import build_score_matrices, compute_crt_from_score_matrix
from .pipeline import CONFIG_PATH, _git, _validate_rows, _write_csv, _write_json, run_batch


DEVELOPMENT_SEED = 2151203
BOOTSTRAP_SEED = 2151204
BATCHES = 250
RESAMPLES = 1999
BOOTSTRAP_DRAWS = 5000
METHODS = ("binary", "pw", "filtered")


def keep_hand(table, tolerance):
    """The EV engine includes exactly the remaining, peek-legal hole ranks."""
    margins = [ev["hit"] - ev["stand"] for ev in table.values()]
    return min(margins) <= tolerance and max(margins) >= -tolerance


def score_session(records, tables, resamples, settings):
    tolerance = settings["binary_tie_tolerance"]
    binary, payoff, observed = build_score_matrices(records, tables, tolerance)
    keep = np.array([keep_hand(table, tolerance) for table in tables])
    filtered = np.where(keep[:, None], payoff, 0.0)
    scores = {"retained_hands": int(keep.sum())}
    for method, matrix in zip(METHODS, (binary, payoff, filtered), strict=True):
        result = compute_crt_from_score_matrix(matrix, observed, resamples, method, settings["alpha"])
        scores[f"{method}_p"] = result.p_value
        scores[f"{method}_flag"] = int(result.flagged)
    return scores


def validate(rows, batches, lengths, rates, draws, alpha):
    _validate_rows(rows, batches, lengths, rates, draws, alpha=alpha)
    # Apply the canonical p-value grid and flag checks to the third method too.
    filtered = [dict(row, pw_p=row["filtered_p"], pw_flag=row["filtered_flag"]) for row in rows]
    _validate_rows(filtered, batches, lengths, rates, draws, alpha=alpha)
    sessions = defaultdict(dict)
    for row in rows:
        sessions[row["batch"], row["N"]][row["bot"], row["regime"], row["nominal_rate"]] = row
    for (_, length), arms in sessions.items():
        counts = {row["retained_hands"] for row in arms.values()}
        if len(counts) != 1 or not 0 <= next(iter(counts)) <= length:
            raise ValueError("Public hand mask differs across paired arms or exceeds session length")
        for row in arms.values():
            if row["retained_hands"] == 0 and row["filtered_p"] != 1.0:
                raise ValueError("All-zero filtered scores must give p = 1")
            if row["nominal_rate"] == 0 and row["hole_accesses"] != 0:
                raise ValueError("Unexpected hole access in a zero-leak or honest arm")
            if row["nominal_rate"] == 1 and row["hole_accesses"] != length:
                raise ValueError("Missing hole access in a full-leak arm")
        for rate, control in [(0.0, arms["basic_strategy", "none", 0.0]),
                              (1.0, arms["hidden_card", "uniform", 1.0])]:
            for regime in ("uniform", "high_impact"):
                arm = arms["hidden_card", regime, rate]
                if any(arm[f"{m}_p"] != control[f"{m}_p"] for m in METHODS):
                    raise ValueError("Paired endpoint scores disagree")


def summarize(rows, batches):
    groups = defaultdict(list)
    for row in rows:
        groups[row["N"], row["bot"], row["regime"], row["nominal_rate"]].append(row)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = rng.integers(batches, size=(BOOTSTRAP_DRAWS, batches))
    summary = []
    for (length, bot, regime, rate), group in sorted(groups.items()):
        ordered = sorted(group, key=lambda row: row["batch"])
        flags = {m: np.array([row[f"{m}_flag"] for row in ordered]) for m in METHODS}
        hands = batches * length
        result = {
            "N": length, "bot": bot, "regime": regime, "nominal_rate": rate, "sessions": batches,
            "realized_rate": sum(r["hole_accesses"] for r in ordered) / hands,
            "changed_action_rate": sum(r["changes_from_fallback"] for r in ordered) / hands,
            "retained_fraction": sum(r["retained_hands"] for r in ordered) / hands,
        }
        for method in METHODS:
            result[f"{method}_flags"] = int(flags[method].sum())
            result[f"{method}_pct"] = round(float(flags[method].mean() * 100), 4)
        for ref in ("pw", "binary"):
            delta = flags["filtered"] - flags[ref]
            low, high = np.quantile(delta[sampled].mean(axis=1) * 100, [.025, .975])
            key = f"filtered_minus_{ref}"
            result[f"{key}_pp"] = round(float(delta.mean() * 100), 4)
            result[f"{key}_low_pp"] = round(float(low), 4)
            result[f"{key}_high_pp"] = round(float(high), 4)
        summary.append(result)
    return summary


def execute(output, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    lengths = config["experiment"]["N_values"]
    rates = config["experiment"]["leak_rates"]
    revision = _git("rev-parse", "HEAD")
    if _git("status", "--porcelain"):
        raise ValueError("Commit the experiment before collecting development data")
    output.mkdir(parents=True, exist_ok=False)
    tasks = [(i, DEVELOPMENT_SEED, lengths, rates, RESAMPLES, "basic_strategy", config)
             for i in range(BATCHES)]
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for completed, (session_rows, _) in enumerate(
            pool.map(partial(run_batch, score_session=score_session), tasks), 1
        ):
            rows.extend(session_rows)
            if completed % 25 == 0:
                print(f"Completed {completed}/{BATCHES} batches", flush=True)
    validate(rows, BATCHES, lengths, rates, RESAMPLES, config["crt"]["alpha"])
    summary = summarize(rows, BATCHES)
    raw_path = output / "paired_sessions.csv"
    _write_csv(raw_path, rows)
    _write_csv(output / "conditions.csv", summary)
    manifest = {
        "status": "complete", "mode": "development-payoff-filter", "git_revision": revision,
        "seed": DEVELOPMENT_SEED, "batches": BATCHES, "B": RESAMPLES, "rows": len(rows),
        "conditions": len(summary), "lengths": lengths, "rates": rates,
        "fallback": "basic_strategy", "crt": config["crt"], "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS, "intervals": "pointwise paired batch percentile 95%",
        "python": platform.python_version(), "numpy": np.__version__, "workers": workers,
        "wall_seconds": round(perf_counter() - start, 2),
        "raw_csv_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
    }
    _write_json(output / "manifest.json", manifest)
    print(f"Verified {len(rows)} paired rows and {len(summary)} conditions in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    execute(args.output, args.workers)
