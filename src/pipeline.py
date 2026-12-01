"""Run paired CRT experiments on separate pilot, calibration, and final seeds."""

from __future__ import annotations

import argparse
import csv
import ctypes
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from threading import Event, Thread
import json
import math
import platform
import subprocess

import numpy as np

from .bots import (
    BasicStrategyBot, ExactCompositionBot, FROZEN_HIGH_IMPACT_THRESHOLDS,
    HIGH_IMPACT_DEV_HANDS, HIGH_IMPACT_DEV_SEED, HiddenCardBot, HiLoCounterBot,
    evaluate_hand_with_bot,
)
from .crt import run_paired_crt, sample_hole_rank_matrix
from .ev_engine import EVEngine
from .simulator import deal_audited_hand


PILOT_SEED = 821608
CALIBRATION_SEED = 907301
FINAL_SMOKE_SEED = 907302
FINAL_SEED = 907303
CALIBRATION_SESSIONS = 250
CALIBRATION_FAMILY_ALPHA = 0.05
CONFIRM_CALIBRATION_SEED = 907306
CONFIRM_CALIBRATION_SESSIONS = 750
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment_config.json"
MEMORY_INTERVAL = 0.01
MEMORY_METHOD = "worker resident bytes sampled every 10 ms, including stage boundaries"


def resident_bytes() -> int:
    """Return current worker working set (Windows) or RSS (Linux)."""
    if platform.system() == "Windows":
        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("size", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                ("peak", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
                ("peak_nonpaged_pool", ctypes.c_size_t), ("nonpaged_pool", ctypes.c_size_t),
                ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
            ]

        counters = MemoryCounters()
        counters.size = ctypes.sizeof(counters)
        dll = ctypes.windll
        dll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = dll.kernel32.GetCurrentProcess()
        if not dll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(handle), ctypes.byref(counters), counters.size
        ):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.working_set
    if platform.system() == "Linux":
        import os
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    raise OSError("The pilot memory sampler supports Windows and Linux")


class StageProfile:
    """Sample resident memory while measuring a single worker stage."""

    def __enter__(self):
        self.baseline = self.peak = resident_bytes()
        self.stop = Event()
        self.thread = Thread(target=self._sample, daemon=True)
        self.start = perf_counter()
        self.thread.start()
        return self

    def _sample(self):
        while not self.stop.wait(MEMORY_INTERVAL):
            self.peak = max(self.peak, resident_bytes())

    def __exit__(self, *_):
        self.seconds = perf_counter() - self.start
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, resident_bytes())


def _arms(engine, rates, fallback):
    yield from (
        (BasicStrategyBot(), "none", 0.0),
        (HiLoCounterBot(), "none", 0.0),
        (ExactCompositionBot(engine), "none", 0.0),
    )
    for regime in ("uniform", "high_impact"):
        for rate in rates:
            yield HiddenCardBot(regime, rate, engine, fallback=fallback), regime, rate


def _paired_scores(records, tables, resamples, settings):
    paired = run_paired_crt(
        records, ev_tables=tables, resample_indices=resamples, alpha=settings["alpha"],
        binary_tie_tolerance=settings["binary_tie_tolerance"],
    )
    return {
        "binary_p": paired.binary.p_value, "pw_p": paired.pw.p_value,
        "binary_flag": int(paired.binary.flagged), "pw_flag": int(paired.pw.flagged),
    }


def run_batch(task, *, score_session=_paired_scores):
    """Generate independent deals once per replicate and reuse their prefixes."""
    batch, seed, lengths, rates, B, fallback, config = task
    deal_seed, leak_seed, crt_seed = np.random.SeedSequence([seed, batch]).spawn(3)
    deal_rng = np.random.default_rng(deal_seed)
    rules = config["game_rules"]
    hands = [
        deal_audited_hand(deal_rng, rules["revealed_prefix_min"], rules["revealed_prefix_max"])
        for _ in range(max(lengths))
    ]
    engine = EVEngine()
    with StageProfile() as ev_profile:
        tables = [engine.conditional_ev_table(hand.public_state) for hand in hands]
        public_evs = [engine.public_ev(hand.public_state) for hand in hands]
        engine.clear_cache()
    conditions = []
    for bot, regime, rate in _arms(engine, rates, fallback):
        leak_rng = np.random.default_rng(leak_seed)
        records = [
            evaluate_hand_with_bot(hand, bot, leak_rng, table, public_ev, play_out=False)
            for hand, table, public_ev in zip(hands, tables, public_evs, strict=True)
        ]
        conditions.append((bot.name, regime, rate, records))

    rows = []
    with StageProfile() as crt_profile:
        resamples = sample_hole_rank_matrix(
            [hand.public_state for hand in hands], B, np.random.default_rng(crt_seed)
        )
        for name, regime, rate, records in conditions:
            for length in lengths:
                session = records[:length]
                scores = score_session(session, tables[:length], resamples[:length], config["crt"])
                rows.append({
                    "batch": batch, "N": length, "bot": name, "regime": regime,
                    "nominal_rate": rate, "B": B,
                    "hole_accesses": sum(record.hole_accessed for record in session),
                    "changes_from_fallback": sum(record.differed_from_honest for record in session),
                    **scores,
                })
    profile = {
        "batch": batch, "ev_seconds": ev_profile.seconds, "crt_seconds": crt_profile.seconds,
        "ev_baseline_bytes": ev_profile.baseline, "ev_peak_bytes": ev_profile.peak,
        "crt_baseline_bytes": crt_profile.baseline, "crt_peak_bytes": crt_profile.peak,
        "resample_draws": len(hands) * B, "paired_crt_tests": len(rows),
    }
    return rows, profile


def summarize(rows, seed):
    """Estimate paired flag differences by resampling whole session rows."""
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in ("N", "bot", "regime", "nominal_rate"))
        groups.setdefault(key, []).append(row)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8693]))
    summaries = []
    for (length, bot, regime, rate), group in sorted(groups.items()):
        binary = np.array([row["binary_flag"] for row in group])
        weighted = np.array([row["pw_flag"] for row in group])
        diffs = weighted - binary
        draws = rng.integers(len(diffs), size=(2000, len(diffs)))
        low, high = np.quantile(diffs[draws].mean(axis=1), [0.025, 0.975])
        hands = length * len(group)
        summaries.append({
            "N": length, "bot": bot, "regime": regime, "nominal_rate": rate,
            "sessions": len(group),
            "realized_rate": sum(row["hole_accesses"] for row in group) / hands,
            "changed_action_rate": sum(row["changes_from_fallback"] for row in group) / hands,
            "binary_flag_rate": float(binary.mean()), "pw_flag_rate": float(weighted.mean()),
            "paired_difference": float(diffs.mean()),
            "paired_ci_low": float(low), "paired_ci_high": float(high),
        })
    return summaries


def _write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def _validate_rows(rows, sessions, lengths, rates, B, *, alpha=0.05):
    conditions = [
        ("basic_strategy", "none", 0.0),
        ("hilo_counter", "none", 0.0),
        ("exact_composition", "none", 0.0),
    ] + [("hidden_card", regime, rate) for regime in ("uniform", "high_impact") for rate in rates]
    expected = {
        (batch, length, *condition)
        for batch in range(sessions) for length in lengths for condition in conditions
    }
    actual = {
        (r["batch"], r["N"], r["bot"], r["regime"], r["nominal_rate"]) for r in rows
    }
    if actual != expected or len(rows) != len(expected):
        raise ValueError(f"Incomplete or duplicate experiment rows: {len(rows)} of {len(expected)}")
    for row in rows:
        if row["B"] != B or not 0 <= row["changes_from_fallback"] <= row["hole_accesses"] <= row["N"]:
            raise ValueError(f"Invalid experiment record: {row}")
        for method in ("binary", "pw"):
            p_value = row[f"{method}_p"]
            grid = p_value * (B + 1)
            if (not 1 <= grid <= B + 1 or
                    not math.isclose(grid, round(grid), abs_tol=1e-9) or
                    row[f"{method}_flag"] != int(p_value <= alpha)):
                raise ValueError(f"Invalid {method} p-value or flag: {row}")


def _git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=CONFIG_PATH.parents[1], text=True
    ).strip()


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def calibration_decision(summary, alpha):
    """One-sided exact binomial tests with Bonferroni FWER control."""
    threshold = CALIBRATION_FAMILY_ALPHA / (2 * len(summary))
    checks = []
    for group in summary:
        n = group["sessions"]
        for method in ("binary", "pw"):
            flagged = round(group[f"{method}_flag_rate"] * n)
            tail = math.fsum(
                math.comb(n, k) * alpha ** k * (1 - alpha) ** (n - k)
                for k in range(flagged, n + 1)
            )
            rate = flagged / n
            z = 1.959963984540054
            denominator = 1 + z ** 2 / n
            center = (rate + z ** 2 / (2 * n)) / denominator
            half = z * math.sqrt(rate * (1 - rate) / n + z ** 2 / (4 * n ** 2)) / denominator
            checks.append({
                "N": group["N"], "bot": group["bot"], "method": method,
                "flagged": flagged, "sessions": n, "rate": rate,
                "wilson_95_low": max(0.0, center - half),
                "wilson_95_high": min(1.0, center + half),
                "binomial_upper_tail": tail, "inflation_flag": tail <= threshold,
            })
    return {
        "decision": "REVISE" if any(check["inflation_flag"] for check in checks) else "GO",
        "per_test_threshold": threshold, "family_alpha": CALIBRATION_FAMILY_ALPHA,
        "nominal_false_alarm_rate": alpha, "checks": checks,
    }


def _calibration_release(directory, manifest):
    if directory is None or (directory / "INCOMPLETE").exists():
        raise ValueError("Final mode requires a complete --calibration-results directory")
    calibrated = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    release = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    shared = ("git_revision", "config", "lengths", "B", "fallback", "thresholds", "python", "numpy")
    if (calibrated["status"] != "complete" or calibrated["mode"] != "calibration" or
            calibrated["git_status"] or calibrated["seed"] != CALIBRATION_SEED or
            calibrated["sessions"] != CALIBRATION_SESSIONS or
            any(calibrated[key] != manifest[key] for key in shared) or
            release["decision"] != "GO"):
        raise ValueError("Calibration did not release this frozen configuration for final evaluation")
    return {"seed": calibrated["seed"], "check_count": len(release["checks"])}


def execute(output, *, smoke=False, workers, fallback, mode=None, resume=False,
            calibration_results=None):
    if workers < 1:
        raise ValueError("workers must be positive")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    experiment = config["experiment"]
    lengths, rates = experiment["N_values"], experiment["leak_rates"]
    mode = mode or ("smoke" if smoke else "pilot")
    calibration_modes = ("calibration", "confirm-calibration")
    workload = "final" if mode in (*calibration_modes, "final", "final-smoke") else "pilot"
    sessions, B = experiment[workload]["sessions"], experiment[workload]["B"]
    seed = PILOT_SEED
    if mode == "smoke":
        lengths, sessions, B, seed = [3, 6], 2, 39, PILOT_SEED + 1
    elif mode == "final-smoke":
        sessions, seed = 2, FINAL_SMOKE_SEED
    elif mode == "calibration":
        rates, sessions, seed = [], CALIBRATION_SESSIONS, CALIBRATION_SEED
    elif mode == "confirm-calibration":
        rates, sessions, seed = [], CONFIRM_CALIBRATION_SESSIONS, CONFIRM_CALIBRATION_SEED
    elif mode == "final":
        seed = FINAL_SEED

    manifest = {
        "status": "complete", "mode": mode,
        "git_revision": _git("rev-parse", "HEAD"), "git_status": _git("status", "--porcelain"),
        "config": config, "lengths": lengths, "rates": rates, "sessions": sessions,
        "B": B, "seed": seed, "workers": workers, "fallback": fallback,
        "seed_scheme": "SeedSequence([seed, batch]).spawn(3): deal, leak, CRT",
        "pairing": "Conditions and lengths share batch prefixes; uniform rates reuse draws",
        "thresholds": {
            str(rate): threshold if np.isfinite(threshold) else str(threshold)
            for rate, threshold in FROZEN_HIGH_IMPACT_THRESHOLDS.items()
        },
        "threshold_dev_seed": HIGH_IMPACT_DEV_SEED, "threshold_dev_hands": HIGH_IMPACT_DEV_HANDS,
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "memory_method": MEMORY_METHOD,
    }
    if mode in (*calibration_modes, "final") and (manifest["git_status"] or fallback != "basic_strategy"):
        raise ValueError("Calibration and final mode require a clean revision and the Basic Strategy fallback")
    if mode == "final":
        manifest["calibration_release"] = _calibration_release(calibration_results, manifest)

    marker = output / "INCOMPLETE"
    checkpoints = output / "batches"
    run_config = output / "run_config.json"
    if resume:
        if not marker.exists() or json.loads(run_config.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Resume requires an incomplete run with identical revision and parameters")
    else:
        output.mkdir(parents=True, exist_ok=False)
        marker.write_text("Run has not published a completion manifest.\n", encoding="utf-8")
        checkpoints.mkdir()
        _write_json(run_config, manifest)

    start = perf_counter()
    tasks = [
        (batch, seed, lengths, rates, B, fallback, config)
        for batch in range(sessions) if not (checkpoints / f"{batch:04}.json").exists()
    ]
    completed = sessions - len(tasks)
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for batch_rows, profile in executor.map(run_batch, tasks):
                _write_json(checkpoints / f"{profile['batch']:04}.json", [batch_rows, profile])
                completed += 1
                if completed % 10 == 0 or completed == sessions:
                    print(f"Completed {completed}/{sessions} batches", flush=True)

    rows, profiling = [], []
    for batch in range(sessions):
        batch_rows, profile = json.loads((checkpoints / f"{batch:04}.json").read_text(encoding="utf-8"))
        if profile["batch"] != batch or any(row["batch"] != batch for row in batch_rows):
            raise ValueError(f"Invalid checkpoint for batch {batch}")
        rows.extend(batch_rows)
        profiling.append(profile)
    _validate_rows(rows, sessions, lengths, rates, B, alpha=config["crt"]["alpha"])
    summary = summarize(rows, seed)
    for name, data in (("paired_sessions", rows), ("condition_summary", summary), ("profiles", profiling)):
        temporary = output / f"{name}.csv.tmp"
        temporary.unlink(missing_ok=True)
        _write_csv(temporary, data)
        temporary.replace(output / f"{name}.csv")
    if mode in calibration_modes:
        release = calibration_decision(summary, config["crt"]["alpha"])
        _write_json(output / "calibration.json", release)
        print(f"Calibration decision: {release['decision']}", flush=True)
    manifest.update(rows=len(rows), conditions=len(summary), wall_seconds=perf_counter() - start,
                    resumed=resume, batches_this_invocation=len(tasks))
    _write_json(output / "manifest.json", manifest)
    marker.unlink()
    print(f"Verified {len(rows)} paired rows for {len(summary)} conditions in {output}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", dest="mode", action="store_const", const="smoke")
    modes.add_argument("--final-smoke", dest="mode", action="store_const", const="final-smoke")
    modes.add_argument("--calibration", dest="mode", action="store_const", const="calibration")
    modes.add_argument("--confirm-calibration", dest="mode", action="store_const", const="confirm-calibration")
    modes.add_argument("--final", dest="mode", action="store_const", const="final")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--calibration-results", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--fallback", choices=["basic_strategy", "exact_composition"],
                        default="basic_strategy")
    args = parser.parse_args()
    execute(args.output, mode=args.mode, workers=args.workers, fallback=args.fallback,
            resume=args.resume, calibration_results=args.calibration_results)


if __name__ == "__main__":
    main()
