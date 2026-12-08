"""Stealth EV-threshold cheater + non-ML hybrid & normalized PW-CRT benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from .bots import (
    TIE_TOLERANCE,
    BasicStrategyBot,
    ExactCompositionBot,
    HiddenCardBot,
    HiLoCounterBot,
    evaluate_hand_with_bot,
)
from .crt import (
    build_score_matrices,
    compute_crt_from_score_matrix,
    sample_hole_rank_matrix,
)
from .ev_engine import EVEngine
from .payoff_filter_experiment import keep_hand
from .pipeline import CONFIG_PATH, _git, _write_csv, _write_json
from .simulator import AuditRecord, DealtHand, deal_audited_hand, get_peek_conditioned_probs


DEVELOPMENT_SEED = 2151205
HYBRID_CALIBRATION_SEED = 2151301
FINAL_SEED = 907303
BOOTSTRAP_SEED = 2151206
BOOTSTRAP_DRAWS = 5000
STEALTH_DELTAS = (0.15, 0.25, 0.35, 0.50)
ALL_RATES = (0.0, 0.1, 0.25, 0.5, 1.0)
METHODS = ("binary", "pw", "filtered", "norm_pw", "hybrid")
CALIBRATION_FAMILY_ALPHA = 0.05


class StealthThresholdBot:
    """Economically rational cheater that only deviates when realized EV gain >= delta."""

    name: str = "stealth_threshold"

    def __init__(self, delta: float) -> None:
        if delta < 0.0:
            raise ValueError(f"delta must be non-negative; got {delta}.")
        self.delta = float(delta)
        self.leak_regime = f"delta_{delta}" if math.isfinite(delta) else "delta_inf"
        self._fallback = BasicStrategyBot()

    def evaluate_hand(
        self,
        dealt: DealtHand,
        ev_table: Mapping[int, Mapping[str, float]],
    ) -> AuditRecord:
        honest_action = self._fallback.choose_action(dealt.public_state)
        q = ev_table[dealt.dealer_hole]
        if abs(q["hit"] - q["stand"]) <= TIE_TOLERANCE:
            best_action = honest_action
        else:
            best_action = "hit" if q["hit"] > q["stand"] else "stand"

        realized_gain = float(q[best_action] - q[honest_action])
        if best_action != honest_action and realized_gain >= self.delta:
            action = best_action
        else:
            action = honest_action

        return AuditRecord(
            public_state=dealt.public_state,
            action=action,
            hole_rank=dealt.dealer_hole,
            bot_type=self.name,
            leak_regime=self.leak_regime,
            leak_opportunity=True,
            hole_accessed=math.isfinite(self.delta),
            differed_from_honest=(action != honest_action),
            payoff=0,
        )


def _session_null_moments(
    probs_matrix: np.ndarray,
    score_matrix: np.ndarray,
) -> tuple[float, float]:
    """Compute exact analytical session null mean and std from P(H | X)."""
    mu_per_hand = (probs_matrix * score_matrix).sum(axis=1)
    var_per_hand = (probs_matrix * (score_matrix - mu_per_hand[:, None]) ** 2).sum(axis=1)
    mu_sess = float(mu_per_hand.sum())
    std_sess = math.sqrt(max(0.0, float(var_per_hand.sum())))
    return mu_sess, std_sess


def score_session(
    records: Sequence[AuditRecord],
    tables: Sequence[Mapping[int, Mapping[str, float]]],
    resamples: np.ndarray,
    settings: Mapping[str, float],
) -> dict[str, float | int]:
    """Score a session with binary, pw, filtered, norm_pw, and hybrid CRTs."""
    tolerance = float(settings["binary_tie_tolerance"])
    alpha = float(settings["alpha"])
    n_hands = len(records)
    B = int(resamples.shape[1])

    binary, pw, observed = build_score_matrices(records, tables, tolerance)
    keep = np.array([keep_hand(table, tolerance) for table in tables], dtype=bool)
    filtered = np.where(keep[:, None], pw, 0.0)

    probs_matrix = np.vstack([
        get_peek_conditioned_probs(rec.public_state.unseen_counts, rec.public_state.dealer_upcard)
        for rec in records
    ])

    # 1. Variance-normalized filtered PW-CRT (per-hand standardization under P(H | X, A)).
    mu_hand = (probs_matrix * filtered).sum(axis=1)
    var_hand = (probs_matrix * (filtered - mu_hand[:, None]) ** 2).sum(axis=1)
    std_hand = np.sqrt(np.maximum(0.0, var_hand))
    valid_hand = keep & (std_hand > 1e-12)
    norm_pw = np.zeros_like(filtered)
    norm_pw[valid_hand] = (
        (filtered[valid_hand] - mu_hand[valid_hand, None]) / std_hand[valid_hand, None]
    )

    scores: dict[str, float | int] = {"retained_hands": int(keep.sum())}
    for method, matrix in (
        ("binary", binary),
        ("pw", pw),
        ("filtered", filtered),
        ("norm_pw", norm_pw),
    ):
        res = compute_crt_from_score_matrix(matrix, observed, resamples, method, alpha)
        scores[f"{method}_p"] = res.p_value
        scores[f"{method}_flag"] = int(res.flagged)

    # 2. Exact CRT Omnibus: max(Z_binary, Z_filtered_pw) evaluated on identical resamples.
    mu_bin, std_bin = _session_null_moments(probs_matrix, binary)
    mu_fpw, std_fpw = _session_null_moments(probs_matrix, filtered)

    row_ids = np.arange(n_hands, dtype=np.intp)
    if std_bin <= 1e-12 and std_fpw <= 1e-12:
        scores["hybrid_p"] = 1.0
        scores["hybrid_flag"] = 0
        return scores

    if std_bin > 1e-12:
        t_real_bin = float(binary[row_ids, observed].sum())
        t_res_bin = binary[row_ids[:, None], resamples].sum(axis=0)
        z_real_bin = (t_real_bin - mu_bin) / std_bin
        z_res_bin = (t_res_bin - mu_bin) / std_bin
    if std_fpw > 1e-12:
        t_real_fpw = float(filtered[row_ids, observed].sum())
        t_res_fpw = filtered[row_ids[:, None], resamples].sum(axis=0)
        z_real_fpw = (t_real_fpw - mu_fpw) / std_fpw
        z_res_fpw = (t_res_fpw - mu_fpw) / std_fpw

    if std_bin > 1e-12 and std_fpw > 1e-12:
        z_real = max(z_real_bin, z_real_fpw)
        z_res = np.maximum(z_res_bin, z_res_fpw)
    elif std_bin > 1e-12:
        z_real = z_real_bin
        z_res = z_res_bin
    else:
        z_real = z_real_fpw
        z_res = z_res_fpw

    tol = 1e-12 * max(1.0, abs(z_real)) * n_hands
    exceedances = int(np.sum(z_res >= z_real - tol))
    hybrid_p = (1 + exceedances) / float(B + 1)
    scores["hybrid_p"] = hybrid_p
    scores["hybrid_flag"] = int(hybrid_p <= alpha)
    return scores


def run_hybrid_batch(task: tuple) -> list[dict]:
    """Generate independent deals once per batch and score configured arms across N values."""
    batch, seed, lengths, resamples_count, config, honest_only = task
    deal_seed, leak_seed, crt_seed = np.random.SeedSequence([seed, batch]).spawn(3)
    deal_rng = np.random.default_rng(deal_seed)
    rules = config["game_rules"]
    hands = [
        deal_audited_hand(deal_rng, rules["revealed_prefix_min"], rules["revealed_prefix_max"])
        for _ in range(max(lengths))
    ]
    engine = EVEngine()
    tables = [engine.conditional_ev_table(hand.public_state) for hand in hands]
    public_evs = [engine.public_ev(hand.public_state) for hand in hands]
    engine.clear_cache()

    conditions: list[tuple[str, str, float, list[AuditRecord]]] = []

    # 3 Honest bots
    for bot in (BasicStrategyBot(), HiLoCounterBot(), ExactCompositionBot(engine)):
        leak_rng = np.random.default_rng(leak_seed)
        records = [
            evaluate_hand_with_bot(hand, bot, leak_rng, table, pub_ev, play_out=False)
            for hand, table, pub_ev in zip(hands, tables, public_evs, strict=True)
        ]
        conditions.append((bot.name, "none", 0.0, records))

    if not honest_only:
        # 10 Hidden-Card arms (uniform + high_impact across 0.0, 0.1, 0.25, 0.5, 1.0)
        for regime in ("uniform", "high_impact"):
            for rate in ALL_RATES:
                bot = HiddenCardBot(regime, rate, engine, fallback="basic_strategy")
                leak_rng = np.random.default_rng(leak_seed)
                records = [
                    evaluate_hand_with_bot(hand, bot, leak_rng, table, pub_ev, play_out=False)
                    for hand, table, pub_ev in zip(hands, tables, public_evs, strict=True)
                ]
                conditions.append((bot.name, regime, rate, records))

        # 4 Stealth EV-threshold arms
        for delta in STEALTH_DELTAS:
            bot = StealthThresholdBot(delta)
            records = [
                bot.evaluate_hand(hand, table)
                for hand, table in zip(hands, tables, strict=True)
            ]
            conditions.append((bot.name, bot.leak_regime, delta, records))

    resamples = sample_hole_rank_matrix(
        [hand.public_state for hand in hands], resamples_count, np.random.default_rng(crt_seed)
    )
    rows: list[dict] = []
    for name, regime, param, records in conditions:
        for length in lengths:
            session = records[:length]
            scores = score_session(session, tables[:length], resamples[:length], config["crt"])
            rows.append({
                "batch": batch,
                "N": length,
                "bot": name,
                "regime": regime,
                "param": param,
                "B": resamples_count,
                "hole_accesses": sum(r.hole_accessed for r in session),
                "changes_from_fallback": sum(r.differed_from_honest for r in session),
                **scores,
            })
    return rows


def validate_rows(
    rows: Sequence[dict],
    batches: int,
    lengths: Sequence[int],
    resamples_count: int,
    alpha: float,
    honest_only: bool,
) -> None:
    """Validate grid completeness, p-value discretization, and paired endpoints."""
    expected_arms = [
        ("basic_strategy", "none", 0.0),
        ("hilo_counter", "none", 0.0),
        ("exact_composition", "none", 0.0),
    ]
    if not honest_only:
        expected_arms.extend(
            ("hidden_card", regime, rate)
            for regime in ("uniform", "high_impact")
            for rate in ALL_RATES
        )
        expected_arms.extend(
            ("stealth_threshold", f"delta_{delta}", delta) for delta in STEALTH_DELTAS
        )
    expected = {
        (b, length, *arm)
        for b in range(batches)
        for length in lengths
        for arm in expected_arms
    }
    actual = {(r["batch"], r["N"], r["bot"], r["regime"], r["param"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError(f"Row mismatch: got {len(rows)} rows, expected {len(expected)}.")

    sessions = defaultdict(dict)
    for row in rows:
        if row["B"] != resamples_count:
            raise ValueError(f"Unexpected B={row['B']} in row {row}")
        if not 0 <= row["changes_from_fallback"] <= row["hole_accesses"] <= row["N"]:
            raise ValueError(f"Invalid hole_accesses/changes in row {row}")
        for m in METHODS:
            p = row[f"{m}_p"]
            grid = p * (resamples_count + 1)
            if not 1 <= grid <= resamples_count + 1 or not math.isclose(grid, round(grid), abs_tol=1e-9):
                raise ValueError(f"Invalid {m}_p={p} in row {row}")
            if row[f"{m}_flag"] != int(p <= alpha):
                raise ValueError(f"Flag mismatch for {m} in row {row}")
        sessions[row["batch"], row["N"]][row["bot"], row["regime"], row["param"]] = row

    if not honest_only:
        for arms in sessions.values():
            basic = arms["basic_strategy", "none", 0.0]
            for regime in ("uniform", "high_impact"):
                zero_arm = arms["hidden_card", regime, 0.0]
                if any(zero_arm[f"{m}_p"] != basic[f"{m}_p"] for m in METHODS):
                    raise ValueError("0.0 leak arm disagrees with basic_strategy control.")
            u_full = arms["hidden_card", "uniform", 1.0]
            h_full = arms["hidden_card", "high_impact", 1.0]
            if any(u_full[f"{m}_p"] != h_full[f"{m}_p"] for m in METHODS):
                raise ValueError("1.0 leak arms disagree between uniform and high_impact.")


def summarize(rows: Sequence[dict], batches: int) -> list[dict]:
    """Summarize condition flag rates and paired bootstrap 95% intervals."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["N"], row["bot"], row["regime"], row["param"]].append(row)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = rng.integers(batches, size=(BOOTSTRAP_DRAWS, batches))
    summary = []
    comparisons = [
        ("hybrid", "binary"),
        ("hybrid", "filtered"),
        ("filtered", "binary"),
        ("pw", "binary"),
        ("norm_pw", "binary"),
    ]
    for (length, bot, regime, param), group in sorted(groups.items()):
        ordered = sorted(group, key=lambda r: r["batch"])
        flags = {m: np.array([r[f"{m}_flag"] for r in ordered]) for m in METHODS}
        hands = batches * length
        entry: dict[str, object] = {
            "N": length,
            "bot": bot,
            "regime": regime,
            "param": param,
            "sessions": batches,
            "realized_rate": round(sum(r["hole_accesses"] for r in ordered) / hands, 5),
            "changed_action_rate": round(sum(r["changes_from_fallback"] for r in ordered) / hands, 5),
            "retained_fraction": round(sum(r["retained_hands"] for r in ordered) / hands, 5),
        }
        for method in METHODS:
            entry[f"{method}_flags"] = int(flags[method].sum())
            entry[f"{method}_pct"] = round(float(flags[method].mean() * 100), 2)
        for lhs, rhs in comparisons:
            delta = flags[lhs] - flags[rhs]
            low, high = np.quantile(delta[sampled].mean(axis=1) * 100, [0.025, 0.975])
            key = f"{lhs}_minus_{rhs}"
            entry[f"{key}_pp"] = round(float(delta.mean() * 100), 2)
            entry[f"{key}_low_pp"] = round(float(low), 2)
            entry[f"{key}_high_pp"] = round(float(high), 2)
        summary.append(entry)
    return summary


def evaluate_calibration(summary: Sequence[dict], alpha: float) -> dict:
    """One-sided exact binomial calibration check with Bonferroni FWER control."""
    cutoff_all = CALIBRATION_FAMILY_ALPHA / (len(METHODS) * len(summary))
    cutoff_bh = CALIBRATION_FAMILY_ALPHA / (2 * len(summary))
    z = 1.959963984540054

    checks = []
    for group in summary:
        n = int(group["sessions"])
        for method in METHODS:
            flagged = int(group[f"{method}_flags"])
            tail = math.fsum(
                math.comb(n, k) * (alpha ** k) * ((1.0 - alpha) ** (n - k))
                for k in range(flagged, n + 1)
            )
            rate = flagged / n
            denom = 1.0 + (z ** 2) / n
            center = (rate + (z ** 2) / (2 * n)) / denom
            half = z * math.sqrt((rate * (1.0 - rate) + (z ** 2) / (4 * n)) / n) / denom
            checks.append({
                "N": group["N"],
                "bot": group["bot"],
                "method": method,
                "flagged": flagged,
                "sessions": n,
                "rate": round(rate, 6),
                "wilson_low": round(max(0.0, center - half), 6),
                "wilson_high": round(min(1.0, center + half), 6),
                "binomial_p": tail,
                "exceeded_all60": tail <= cutoff_all,
                "exceeded_bh24": (method in ("binary", "hybrid")) and (tail <= cutoff_bh),
            })

    failures_all = [c for c in checks if c["exceeded_all60"]]
    failures_bh = [c for c in checks if c["exceeded_bh24"]]
    decision = "GO" if (not failures_all and not failures_bh) else "REVISE"
    return {
        "decision": decision,
        "alpha": alpha,
        "family_alpha": CALIBRATION_FAMILY_ALPHA,
        "cutoff_all60": cutoff_all,
        "cutoff_bh24": cutoff_bh,
        "failures_all60": len(failures_all),
        "failures_bh24": len(failures_bh),
        "checks": checks,
    }


def execute(
    mode: str,
    output: Path,
    workers: int,
    batches: int,
    resamples_count: int,
    calibration_results: Path | None = None,
    seed_override: int | None = None,
    allow_dirty: bool = False,
) -> dict:
    if workers < 1 or batches < 1 or resamples_count < 1:
        raise ValueError("workers, batches, and resamples must be positive")
    if mode in ("calibration", "final") and not allow_dirty and _git("status", "--porcelain"):
        raise ValueError(
            "Working tree has uncommitted changes; commit before running calibration/final or pass --allow-dirty."
        )
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    lengths = config["experiment"]["N_values"]
    alpha = float(config["crt"]["alpha"])
    revision = _git("rev-parse", "HEAD")

    if mode == "calibration":
        honest_only = True
        seed = HYBRID_CALIBRATION_SEED if seed_override is None else seed_override
    elif mode == "dev":
        honest_only = False
        seed = DEVELOPMENT_SEED if seed_override is None else seed_override
    elif mode == "final":
        if calibration_results is None:
            raise ValueError("--calibration-results is required in final mode.")
        cal_path = calibration_results / "calibration.json"
        if not cal_path.exists():
            raise ValueError(f"Missing calibration.json in {calibration_results}.")
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        if cal_data.get("decision") != "GO":
            raise ValueError(
                f"Calibration decision is {cal_data.get('decision')!r}; refusing to run held-out seed."
            )
        honest_only = False
        seed = FINAL_SEED if seed_override is None else seed_override
    else:
        raise ValueError(f"Unsupported mode {mode!r}.")

    output.mkdir(parents=True, exist_ok=False)
    tasks = [
        (i, seed, lengths, resamples_count, config, honest_only)
        for i in range(batches)
    ]
    start = perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for completed, batch_rows in enumerate(pool.map(run_hybrid_batch, tasks), 1):
            rows.extend(batch_rows)
            if completed % 25 == 0 or completed == batches:
                print(f"[{mode}] Completed {completed}/{batches} batches", flush=True)

    validate_rows(rows, batches, lengths, resamples_count, alpha, honest_only=honest_only)
    summary = summarize(rows, batches)

    raw_path = output / "paired_sessions.csv"
    _write_csv(raw_path, rows)
    _write_csv(output / "conditions.csv", summary)

    cal_report = None
    if mode == "calibration":
        cal_report = evaluate_calibration(summary, alpha)
        _write_json(output / "calibration.json", cal_report)

    manifest = {
        "status": "complete",
        "mode": f"hybrid-stealth-{mode}",
        "git_revision": revision,
        "seed": seed,
        "batches": batches,
        "B": resamples_count,
        "rows": len(rows),
        "conditions": len(summary),
        "lengths": lengths,
        "rates": [] if honest_only else list(ALL_RATES),
        "stealth_deltas": [] if honest_only else list(STEALTH_DELTAS),
        "crt": config["crt"],
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "workers": workers,
        "wall_seconds": round(perf_counter() - start, 2),
        "raw_csv_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
    }
    if cal_report is not None:
        manifest["calibration_decision"] = cal_report["decision"]
    _write_json(output / "manifest.json", manifest)
    print(f"[{mode}] Verified {len(rows)} paired rows and {len(summary)} conditions in {output}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dev", "calibration", "final"), default="dev")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--batches", type=int, default=None)
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--calibration-results", type=Path, default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    default_batches = {"dev": 100, "calibration": 250, "final": 500}[args.mode]
    default_resamples = {"dev": 999, "calibration": 1999, "final": 1999}[args.mode]
    execute(
        mode=args.mode,
        output=args.output,
        workers=args.workers,
        batches=args.batches if args.batches is not None else default_batches,
        resamples_count=args.resamples if args.resamples is not None else default_resamples,
        calibration_results=args.calibration_results,
        allow_dirty=args.allow_dirty,
    )


if __name__ == "__main__":
    main()
