"""Run and profile the paired Phase 8 pilot on reproducible development seeds."""

from __future__ import annotations

import argparse
import csv
import ctypes
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from threading import Event, Thread
import json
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


def run_batch(task):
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
                paired = run_paired_crt(
                    session, ev_tables=tables[:length], resample_indices=resamples[:length],
                    alpha=config["crt"]["alpha"],
                    binary_tie_tolerance=config["crt"]["binary_tie_tolerance"],
                )
                rows.append({
                    "batch": batch, "N": length, "bot": name, "regime": regime,
                    "nominal_rate": rate, "B": B,
                    "hole_accesses": sum(record.hole_accessed for record in session),
                    "changes_from_fallback": sum(record.differed_from_honest for record in session),
                    "binary_p": paired.binary.p_value, "pw_p": paired.pw.p_value,
                    "binary_flag": int(paired.binary.flagged), "pw_flag": int(paired.pw.flagged),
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


def _validate_rows(rows, sessions, lengths, rates, B):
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
        raise ValueError(f"Incomplete or duplicate pilot rows: {len(rows)} of {len(expected)}")
    for row in rows:
        if row["B"] != B or not 0 <= row["changes_from_fallback"] <= row["hole_accesses"] <= row["N"]:
            raise ValueError(f"Invalid pilot record: {row}")


def _git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=CONFIG_PATH.parents[1], text=True
    ).strip()


def execute(output, *, smoke, workers, fallback):
    if workers < 1:
        raise ValueError("workers must be positive")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    experiment = config["experiment"]
    lengths, rates = experiment["N_values"], experiment["leak_rates"]
    sessions, B = experiment["pilot"]["sessions"], experiment["pilot"]["B"]
    seed = PILOT_SEED
    if smoke:
        lengths, sessions, B, seed = [3, 6], 2, 39, PILOT_SEED + 1

    manifest = {
        "status": "complete", "mode": "smoke" if smoke else "pilot",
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
    output.mkdir(parents=True, exist_ok=False)
    (output / "INCOMPLETE").write_text("Run has not published a completion manifest.\n", encoding="utf-8")
    start = perf_counter()
    rows, profiling = [], []
    tasks = [(batch, seed, lengths, rates, B, fallback, config) for batch in range(sessions)]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for batch_rows, profile in executor.map(run_batch, tasks):
            rows.extend(batch_rows)
            profiling.append(profile)
            if len(profiling) % 10 == 0 or len(profiling) == sessions:
                print(f"Completed {len(profiling)}/{sessions} batches", flush=True)

    _validate_rows(rows, sessions, lengths, rates, B)
    summary = summarize(rows, seed)
    _write_csv(output / "paired_sessions.csv", rows)
    _write_csv(output / "condition_summary.csv", summary)
    _write_csv(output / "profiles.csv", profiling)
    manifest.update(rows=len(rows), conditions=len(summary), wall_seconds=perf_counter() - start)
    temporary_manifest = output / "manifest.tmp"
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(output / "manifest.json")
    (output / "INCOMPLETE").unlink()
    print(f"Verified {len(rows)} paired rows for {len(summary)} conditions in {output}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--fallback", choices=["basic_strategy", "exact_composition"],
                        default="basic_strategy")
    args = parser.parse_args()
    execute(args.output, smoke=args.smoke, workers=args.workers, fallback=args.fallback)


if __name__ == "__main__":
    main()
