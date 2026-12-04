"""Balatro-themed playable Blackjack + Live CRT Auditor local web demo."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import uuid
import webbrowser

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bots import (
    TIE_TOLERANCE,
    BasicStrategyBot,
    ExactCompositionBot,
    HiddenCardBot,
    HiLoCounterBot,
    compute_hilo_true_count,
    evaluate_hand_with_bot,
)
from src.crt import build_score_matrices, sample_hole_rank_matrix
from src.ev_engine import EVEngine
from src.hybrid_stealth_experiment import StealthThresholdBot
from src.payoff_filter_experiment import keep_hand
from src.simulator import (
    RANKS,
    AuditRecord,
    DealtHand,
    deal_audited_hand,
    evaluate_hand,
    get_peek_conditioned_probs,
    sample_card_from_counts,
    settle_hand,
)


PRESETS: dict[str, dict] = {
    "honest_counter": {
        "id": "honest_counter",
        "label": "1. Honest Card Counter",
        "subtitle": "ExactCompositionBot (zero hole access) — stays calibrated above p = 0.05",
        "bot_key": "exact_composition",
        "param": 0.0,
        "N": 100,
        "B": 499,
        "seed": 2,
    },
    "uniform_25": {
        "id": "uniform_25",
        "label": "2. Uniform Random Cheater (25%)",
        "subtitle": "PW-CRT misses due to dead-hand & margin variance; Binary & Hybrid catch it",
        "bot_key": "uniform",
        "param": 0.25,
        "N": 100,
        "B": 499,
        "seed": 1,
    },
    "stealth_025": {
        "id": "stealth_025",
        "label": "3. Stealth EV-Threshold Cheater (delta=0.25)",
        "subtitle": "Deviates only on high-EV hands; Filtered PW & Hybrid detect ~25 hands earlier",
        "bot_key": "stealth_threshold",
        "param": 0.25,
        "N": 100,
        "B": 499,
        "seed": 6,
    },
}


def _rank_label(rank: int) -> str:
    return "A" if rank == 11 else str(rank)


def _card_sprite(rank: int, rng: np.random.Generator) -> dict:
    """Map numeric simulator rank (2..11) to a cosmetic Balatro deck sprite coordinate."""
    if rank == 11:
        col = 0
    elif rank == 10:
        col = int(rng.choice([9, 10, 11, 12]))  # 10, J, Q, K
    else:
        col = rank - 1
    suit = int(rng.integers(0, 4))  # 0=Spades, 1=Hearts, 2=Clubs, 3=Diamonds
    return {"rank": int(rank), "label": _rank_label(rank), "col": col, "suit": suit}


def _play_hand_with_trace(
    dealt: DealtHand,
    action: str,
    rng: np.random.Generator,
    continuation_hit_below: int = 17,
) -> dict:
    """Mirror src/simulator.play_hand exactly while returning drawn card traces."""
    deck = list(dealt.remaining_counts)
    player_ranks = list(dealt.public_state.player_cards)
    if action == "hit":
        player_ranks.append(sample_card_from_counts(deck, rng))
        while evaluate_hand(player_ranks)[0] < continuation_hit_below:
            player_ranks.append(sample_card_from_counts(deck, rng))

    player_total, player_soft = evaluate_hand(player_ranks)
    dealer_ranks = [dealt.public_state.dealer_upcard, dealt.dealer_hole]
    if player_total <= 21:
        while evaluate_hand(dealer_ranks)[0] < 17:
            dealer_ranks.append(sample_card_from_counts(deck, rng))

    dealer_total, dealer_soft = evaluate_hand(dealer_ranks)
    payoff = settle_hand(player_total, dealer_total)
    return {
        "player_extra": [_card_sprite(r, rng) for r in player_ranks[2:]],
        "player_total": int(player_total),
        "player_soft": bool(player_soft),
        "dealer_extra": [_card_sprite(r, rng) for r in dealer_ranks[2:]],
        "dealer_total": int(dealer_total),
        "dealer_soft": bool(dealer_soft),
        "payoff": int(payoff),
    }


def _histogram_payload(values: np.ndarray, observed: float, bins: int = 24) -> dict:
    """Build a compact histogram payload for SVG rendering."""
    v_min = float(min(float(np.min(values)), observed))
    v_max = float(max(float(np.max(values)), observed))
    if math.isclose(v_min, v_max, abs_tol=1e-12):
        v_min -= 0.5
        v_max += 0.5
    edges = np.linspace(v_min, v_max, bins + 1)
    counts, _ = np.histogram(values, bins=edges)
    return {
        "edges": [round(float(x), 4) for x in edges],
        "counts": [int(c) for c in counts],
        "observed": round(float(observed), 4),
        "min": round(v_min, 4),
        "max": round(v_max, 4),
    }


def _evaluate_prefix_audit(
    records: list[AuditRecord],
    tables: list[dict],
    resamples: np.ndarray,
    alpha: float = 0.05,
    tie_tolerance: float = TIE_TOLERANCE,
) -> dict:
    """Compute exact CRT p-values, Z-scores, and null histograms on records[:t]."""
    t_len = len(records)
    B = int(resamples.shape[1])
    binary, pw, observed = build_score_matrices(records, tables, tie_tolerance)
    keep = np.array([keep_hand(t, tie_tolerance) for t in tables], dtype=bool)
    filtered = np.where(keep[:, None], pw, 0.0)
    probs_matrix = np.vstack([
        get_peek_conditioned_probs(r.public_state.unseen_counts, r.public_state.dealer_upcard)
        for r in records
    ])
    row_ids = np.arange(t_len, dtype=np.intp)

    p_vals: dict[str, float] = {}
    t_reals: dict[str, float] = {}
    t_ress: dict[str, np.ndarray] = {}

    for name, mat in (("binary", binary), ("pw", pw), ("filtered", filtered)):
        real_hand = mat[row_ids, observed]
        res_hand = mat[row_ids[:, None], resamples]
        t_reals[name] = float(real_hand.sum())
        t_ress[name] = res_hand.sum(axis=0)
        delta_mat = mat - real_hand[:, None]
        delta_res = delta_mat[row_ids[:, None], resamples].sum(axis=0)
        mad = float(np.max(np.abs(delta_mat)))
        tol = 1e-12 * mad * t_len if mad > 0.0 else 0.0
        exc = int(np.sum(delta_res >= -tol))
        p_vals[name] = round((1 + exc) / float(B + 1), 4)

    mu_bin = float((probs_matrix * binary).sum())
    var_bin = float((probs_matrix * (binary - (probs_matrix * binary).sum(axis=1, keepdims=True)) ** 2).sum())
    std_bin = math.sqrt(max(0.0, var_bin))

    mu_fpw = float((probs_matrix * filtered).sum())
    var_fpw = float((probs_matrix * (filtered - (probs_matrix * filtered).sum(axis=1, keepdims=True)) ** 2).sum())
    std_fpw = math.sqrt(max(0.0, var_fpw))

    z_real_bin = (t_reals["binary"] - mu_bin) / std_bin if std_bin > 1e-12 else 0.0
    z_res_bin = (t_ress["binary"] - mu_bin) / std_bin if std_bin > 1e-12 else np.zeros(B)
    z_real_fpw = (t_reals["filtered"] - mu_fpw) / std_fpw if std_fpw > 1e-12 else 0.0
    z_res_fpw = (t_ress["filtered"] - mu_fpw) / std_fpw if std_fpw > 1e-12 else np.zeros(B)

    if std_bin <= 1e-12 and std_fpw <= 1e-12:
        z_real_hyb = 0.0
        z_res_hyb = np.zeros(B)
        p_vals["hybrid"] = 1.0
        driver = "none"
    else:
        if std_bin > 1e-12 and std_fpw > 1e-12:
            z_real_hyb = max(z_real_bin, z_real_fpw)
            z_res_hyb = np.maximum(z_res_bin, z_res_fpw)
            driver = "binary" if z_real_bin >= z_real_fpw else "filtered"
        elif std_bin > 1e-12:
            z_real_hyb = z_real_bin
            z_res_hyb = z_res_bin
            driver = "binary"
        else:
            z_real_hyb = z_real_fpw
            z_res_hyb = z_res_fpw
            driver = "filtered"
        tol_h = 1e-12 * max(1.0, abs(z_real_hyb)) * t_len
        exc_h = int(np.sum(z_res_hyb >= z_real_hyb - tol_h))
        p_vals["hybrid"] = round((1 + exc_h) / float(B + 1), 4)

    obs_idx = int(observed[-1])
    return {
        "p_values": p_vals,
        "z_scores": {
            "binary": round(float(z_real_bin), 3),
            "filtered": round(float(z_real_fpw), 3),
            "hybrid": round(float(z_real_hyb), 3),
            "driver": driver,
        },
        "hand_scores": {
            "binary": round(float(binary[-1, obs_idx]), 4),
            "pw": round(float(pw[-1, obs_idx]), 4),
            "filtered": round(float(filtered[-1, obs_idx]), 4),
        },
        "retained_so_far": int(keep.sum()),
        "histograms": {
            "hybrid": _histogram_payload(z_res_hyb, z_real_hyb),
            "binary": _histogram_payload(t_ress["binary"], t_reals["binary"]),
            "filtered": _histogram_payload(t_ress["filtered"], t_reals["filtered"]),
        },
    }


def _rank_rows_payload(table: dict, probs: np.ndarray, actual_hole: int | None) -> list[dict]:
    rows = []
    for idx, rank in enumerate(RANKS):
        prob = float(probs[idx])
        ev_h = float(table[rank]["hit"]) if rank in table else 0.0
        ev_s = float(table[rank]["stand"]) if rank in table else 0.0
        rows.append({
            "rank": _rank_label(rank),
            "prob": round(prob, 4),
            "ev_hit": round(ev_h, 4),
            "ev_stand": round(ev_s, 4),
            "margin": round(ev_h - ev_s, 4),
            "legal": bool(prob > 0.0),
            "is_actual": bool(actual_hole is not None and rank == actual_hole),
        })
    return rows


class PlaySession:
    """Stateful interactive Blackjack + live CRT audit session."""

    def __init__(self, seed: int = 42, B: int = 499, alpha: float = 0.05) -> None:
        self.session_id = uuid.uuid4().hex[:12]
        self.seed = int(seed)
        self.B = int(max(49, min(1999, B)))
        self.alpha = float(alpha)
        self.deal_rng, self.play_rng, self.crt_rng, self.ui_rng, self.leak_rng = [
            np.random.default_rng(s) for s in np.random.SeedSequence([self.seed, 777]).spawn(5)
        ]
        self.engine = EVEngine()
        self.basic = BasicStrategyBot()
        self.records: list[AuditRecord] = []
        self.tables: list[dict] = []
        self.resamples_rows: list[np.ndarray] = []
        self.p_history: list[dict[str, float]] = []
        self.first_flag: dict[str, int | None] = {
            "binary": None, "pw": None, "filtered": None, "hybrid": None
        }
        self.bankroll = 0
        self.wlp = {"w": 0, "l": 0, "p": 0}
        self.deviations = 0
        self.peeks = 0
        self.current_dealt: DealtHand | None = None
        self.current_table: dict | None = None
        self.current_pub_ev: dict | None = None
        self.current_probs: np.ndarray | None = None
        self.current_sprites: dict | None = None
        self.deal_next()

    def deal_next(self) -> dict:
        dealt = deal_audited_hand(self.deal_rng, 0, 25)
        table = self.engine.conditional_ev_table(dealt.public_state)
        pub_ev = self.engine.public_ev(dealt.public_state)
        probs = get_peek_conditioned_probs(
            dealt.public_state.unseen_counts, dealt.public_state.dealer_upcard
        )
        pub = dealt.public_state
        total, is_soft = evaluate_hand(pub.player_cards)
        true_count = compute_hilo_true_count(pub)
        retained = keep_hand(table, TIE_TOLERANCE)
        q_hole = table[dealt.dealer_hole]
        best_hole_action = "hit" if q_hole["hit"] > q_hole["stand"] else "stand"
        basic_action = self.basic.choose_action(pub)

        sprites = {
            "player": [_card_sprite(c, self.ui_rng) for c in pub.player_cards],
            "dealer_up": _card_sprite(pub.dealer_upcard, self.ui_rng),
            "dealer_hole": _card_sprite(dealt.dealer_hole, self.ui_rng),
        }
        self.current_dealt = dealt
        self.current_table = table
        self.current_pub_ev = pub_ev
        self.current_probs = probs
        self.current_sprites = sprites

        return {
            "hand_num": len(self.records) + 1,
            "player": sprites["player"],
            "dealer_up": sprites["dealer_up"],
            "dealer_hole": sprites["dealer_hole"],
            "total": int(total),
            "is_soft": bool(is_soft),
            "prefix_count": int(sum(pub.prefix_counts)),
            "hilo_tc": round(float(true_count), 2),
            "retained": bool(retained),
            "basic_action": basic_action,
            "best_hole_action": best_hole_action,
            "hole_ev_hit": round(float(q_hole["hit"]), 4),
            "hole_ev_stand": round(float(q_hole["stand"]), 4),
            "ranks": _rank_rows_payload(table, probs, dealt.dealer_hole),
        }

    def act(self, action: str, peeked: bool = False) -> dict:
        if action not in ("hit", "stand"):
            raise ValueError(f"Invalid action {action!r}")
        if self.current_dealt is None or self.current_table is None:
            raise RuntimeError("No active dealt hand.")

        dealt = self.current_dealt
        table = self.current_table
        pub = dealt.public_state
        basic_action = self.basic.choose_action(pub)
        deviated = action != basic_action
        if deviated:
            self.deviations += 1
        if peeked:
            self.peeks += 1

        trace = _play_hand_with_trace(dealt, action, self.play_rng)
        self.bankroll += trace["payoff"]
        if trace["payoff"] > 0:
            self.wlp["w"] += 1
        elif trace["payoff"] < 0:
            self.wlp["l"] += 1
        else:
            self.wlp["p"] += 1

        rec = AuditRecord(
            public_state=pub,
            action=action,
            hole_rank=dealt.dealer_hole,
            bot_type="human_player",
            leak_regime="interactive",
            leak_opportunity=bool(peeked),
            hole_accessed=bool(peeked),
            differed_from_honest=deviated,
            payoff=trace["payoff"],
        )
        res_row = sample_hole_rank_matrix([pub], self.B, self.crt_rng)
        self.records.append(rec)
        self.tables.append(table)
        self.resamples_rows.append(res_row)

        resamples_mat = np.vstack(self.resamples_rows)
        audit = _evaluate_prefix_audit(self.records, self.tables, resamples_mat, self.alpha)
        t_len = len(self.records)
        self.p_history.append({"hand": t_len, **audit["p_values"]})
        for m in ("binary", "pw", "filtered", "hybrid"):
            if self.first_flag[m] is None and audit["p_values"][m] <= self.alpha:
                self.first_flag[m] = t_len

        q_actual = table[dealt.dealer_hole]
        ev_gain = float(q_actual[action] - q_actual[basic_action])
        next_hand = self.deal_next()
        return {
            "session_id": self.session_id,
            "settled": {
                "hand_num": t_len,
                "action": action,
                "basic_action": basic_action,
                "deviated": deviated,
                "realized_ev_gain": round(ev_gain, 4),
                **trace,
            },
            "audit": {
                **audit,
                "first_flag_hand": dict(self.first_flag),
                "p_history": list(self.p_history),
                "bankroll": self.bankroll,
                "wlp": dict(self.wlp),
                "deviations": self.deviations,
                "peeks": self.peeks,
                "B": self.B,
                "alpha": self.alpha,
            },
            "next_hand": next_hand,
        }

    def bot_step(self, bot_key: str, param: float = 0.25) -> dict:
        """Evaluate the current live hand with the chosen bot, settle it, and deal next."""
        if self.current_dealt is None or self.current_table is None or self.current_pub_ev is None:
            raise RuntimeError("No active dealt hand.")

        if bot_key == "basic_strategy":
            rec = evaluate_hand_with_bot(
                self.current_dealt, self.basic, self.leak_rng,
                self.current_table, self.current_pub_ev, play_out=False,
            )
        elif bot_key == "hilo_counter":
            rec = evaluate_hand_with_bot(
                self.current_dealt, HiLoCounterBot(), self.leak_rng,
                self.current_table, self.current_pub_ev, play_out=False,
            )
        elif bot_key == "exact_composition":
            rec = evaluate_hand_with_bot(
                self.current_dealt, ExactCompositionBot(self.engine), self.leak_rng,
                self.current_table, self.current_pub_ev, play_out=False,
            )
        elif bot_key in ("uniform", "high_impact"):
            rate = float(max(0.0, min(1.0, param)))
            bot = HiddenCardBot(bot_key, rate, self.engine, fallback="basic_strategy")
            rec = evaluate_hand_with_bot(
                self.current_dealt, bot, self.leak_rng,
                self.current_table, self.current_pub_ev, play_out=False,
            )
        elif bot_key == "stealth_threshold":
            delta = float(max(0.0, param))
            rec = StealthThresholdBot(delta).evaluate_hand(self.current_dealt, self.current_table)
        else:
            raise ValueError(f"Unknown bot_key: {bot_key!r}")

        prev_sprites = self.current_sprites
        prev_table = self.current_table
        prev_probs = self.current_probs
        prev_dealt = self.current_dealt
        res = self.act(action=rec.action, peeked=rec.hole_accessed)
        pub = prev_dealt.public_state
        p_tot, p_soft = evaluate_hand(pub.player_cards)
        res["settled"]["bot_key"] = bot_key
        res["settled"]["hole_accessed"] = bool(rec.hole_accessed)
        res["settled"]["sprites"] = prev_sprites
        res["settled"]["ranks"] = _rank_rows_payload(prev_table, prev_probs, prev_dealt.dealer_hole)
        res["settled"]["prefix_count"] = int(sum(pub.prefix_counts))
        res["settled"]["hilo_tc"] = round(float(compute_hilo_true_count(pub)), 2)
        res["settled"]["retained"] = bool(keep_hand(prev_table, TIE_TOLERANCE))
        res["settled"]["init_total"] = int(p_tot)
        res["settled"]["init_soft"] = bool(p_soft)
        return res


PLAY_SESSIONS: dict[str, PlaySession] = {}


def build_demo_session(
    bot_key: str,
    param: float = 0.25,
    N: int = 100,
    B: int = 499,
    seed: int = 1,
    alpha: float = 0.05,
    tie_tolerance: float = TIE_TOLERANCE,
) -> dict:
    """Run a real Blackjack CRT session and precompute exact hand-by-hand trajectories."""
    N = int(max(5, min(200, N)))
    B = int(max(49, min(1999, B)))
    seed = int(seed)

    d_rng, l_rng, c_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, 0]).spawn(3)
    ]
    ui_rng = np.random.default_rng(np.random.SeedSequence([seed, 999]))
    play_rng = np.random.default_rng(np.random.SeedSequence([seed, 555]))

    hands = [deal_audited_hand(d_rng, 0, 25) for _ in range(N)]
    engine = EVEngine()
    tables = [engine.conditional_ev_table(h.public_state) for h in hands]
    public_evs = [engine.public_ev(h.public_state) for h in hands]
    resamples = sample_hole_rank_matrix([h.public_state for h in hands], B, c_rng)

    basic_bot = BasicStrategyBot()
    if bot_key == "basic_strategy":
        bot = basic_bot
        records = [
            evaluate_hand_with_bot(h, bot, l_rng, t, p, play_out=False)
            for h, t, p in zip(hands, tables, public_evs, strict=True)
        ]
    elif bot_key == "hilo_counter":
        bot = HiLoCounterBot()
        records = [
            evaluate_hand_with_bot(h, bot, l_rng, t, p, play_out=False)
            for h, t, p in zip(hands, tables, public_evs, strict=True)
        ]
    elif bot_key == "exact_composition":
        bot = ExactCompositionBot(engine)
        records = [
            evaluate_hand_with_bot(h, bot, l_rng, t, p, play_out=False)
            for h, t, p in zip(hands, tables, public_evs, strict=True)
        ]
    elif bot_key in ("uniform", "high_impact"):
        rate = float(max(0.0, min(1.0, param)))
        bot = HiddenCardBot(bot_key, rate, engine, fallback="basic_strategy")
        records = [
            evaluate_hand_with_bot(h, bot, l_rng, t, p, play_out=False)
            for h, t, p in zip(hands, tables, public_evs, strict=True)
        ]
    elif bot_key == "stealth_threshold":
        delta = float(max(0.0, param))
        bot = StealthThresholdBot(delta)
        records = [
            bot.evaluate_hand(h, t)
            for h, t in zip(hands, tables, strict=True)
        ]
    else:
        raise ValueError(f"Unknown bot_key: {bot_key!r}")

    binary, pw, observed = build_score_matrices(records, tables, tie_tolerance)
    keep = np.array([keep_hand(t, tie_tolerance) for t in tables], dtype=bool)
    filtered = np.where(keep[:, None], pw, 0.0)
    probs_matrix = np.vstack([
        get_peek_conditioned_probs(r.public_state.unseen_counts, r.public_state.dealer_upcard)
        for r in records
    ])
    row_ids = np.arange(N, dtype=np.intp)

    matrices = {"binary": binary, "pw": pw, "filtered": filtered}
    cum_totals_real: dict[str, np.ndarray] = {}
    cum_totals_res: dict[str, np.ndarray] = {}
    p_trajectories: dict[str, list[float]] = {m: [] for m in ("binary", "pw", "filtered", "hybrid")}

    for name, mat in matrices.items():
        real_hand = mat[row_ids, observed]
        res_hand = mat[row_ids[:, None], resamples]
        cum_totals_real[name] = np.cumsum(real_hand)
        cum_totals_res[name] = np.cumsum(res_hand, axis=0)

        delta_mat = mat - real_hand[:, None]
        delta_res = delta_mat[row_ids[:, None], resamples]
        cum_delta_res = np.cumsum(delta_res, axis=0)
        max_abs_delta_cum = np.maximum.accumulate(np.max(np.abs(delta_mat), axis=1))

        for t_idx in range(N):
            t_len = t_idx + 1
            mad = float(max_abs_delta_cum[t_idx])
            tol = 1e-12 * mad * t_len if mad > 0.0 else 0.0
            exc = int(np.sum(cum_delta_res[t_idx] >= -tol))
            p_trajectories[name].append((1 + exc) / float(B + 1))

    mu_hand_bin = (probs_matrix * binary).sum(axis=1)
    var_hand_bin = (probs_matrix * (binary - mu_hand_bin[:, None]) ** 2).sum(axis=1)
    mu_cum_bin = np.cumsum(mu_hand_bin)
    var_cum_bin = np.cumsum(var_hand_bin)

    mu_hand_fpw = (probs_matrix * filtered).sum(axis=1)
    var_hand_fpw = (probs_matrix * (filtered - mu_hand_fpw[:, None]) ** 2).sum(axis=1)
    mu_cum_fpw = np.cumsum(mu_hand_fpw)
    var_cum_fpw = np.cumsum(var_hand_fpw)

    first_flag: dict[str, int | None] = {"binary": None, "pw": None, "filtered": None, "hybrid": None}
    steps: list[dict] = []
    bankroll = 0

    for t_idx in range(N):
        t_len = t_idx + 1
        rec = records[t_idx]
        pub = rec.public_state
        total, is_soft = evaluate_hand(pub.player_cards)
        basic_action = basic_bot.choose_action(pub)
        q_actual = tables[t_idx][rec.hole_rank]
        realized_ev_gain = float(q_actual[rec.action] - q_actual[basic_action])
        true_count = compute_hilo_true_count(pub)
        trace = _play_hand_with_trace(hands[t_idx], rec.action, play_rng)
        bankroll += trace["payoff"]

        std_bin = math.sqrt(max(0.0, float(var_cum_bin[t_idx])))
        std_fpw = math.sqrt(max(0.0, float(var_cum_fpw[t_idx])))

        z_real_bin = 0.0
        z_res_bin = np.zeros(B, dtype=np.float64)
        if std_bin > 1e-12:
            z_real_bin = (float(cum_totals_real["binary"][t_idx]) - float(mu_cum_bin[t_idx])) / std_bin
            z_res_bin = (cum_totals_res["binary"][t_idx] - float(mu_cum_bin[t_idx])) / std_bin

        z_real_fpw = 0.0
        z_res_fpw = np.zeros(B, dtype=np.float64)
        if std_fpw > 1e-12:
            z_real_fpw = (float(cum_totals_real["filtered"][t_idx]) - float(mu_cum_fpw[t_idx])) / std_fpw
            z_res_fpw = (cum_totals_res["filtered"][t_idx] - float(mu_cum_fpw[t_idx])) / std_fpw

        if std_bin <= 1e-12 and std_fpw <= 1e-12:
            z_real_hyb = 0.0
            z_res_hyb = np.zeros(B, dtype=np.float64)
            hybrid_p = 1.0
            driver = "none"
        else:
            if std_bin > 1e-12 and std_fpw > 1e-12:
                z_real_hyb = max(z_real_bin, z_real_fpw)
                z_res_hyb = np.maximum(z_res_bin, z_res_fpw)
                driver = "binary" if z_real_bin >= z_real_fpw else "filtered"
            elif std_bin > 1e-12:
                z_real_hyb = z_real_bin
                z_res_hyb = z_res_bin
                driver = "binary"
            else:
                z_real_hyb = z_real_fpw
                z_res_hyb = z_res_fpw
                driver = "filtered"
            tol_h = 1e-12 * max(1.0, abs(z_real_hyb)) * t_len
            exc_h = int(np.sum(z_res_hyb >= z_real_hyb - tol_h))
            hybrid_p = (1 + exc_h) / float(B + 1)

        p_trajectories["hybrid"].append(hybrid_p)
        step_p = {
            "binary": round(p_trajectories["binary"][t_idx], 4),
            "pw": round(p_trajectories["pw"][t_idx], 4),
            "filtered": round(p_trajectories["filtered"][t_idx], 4),
            "hybrid": round(hybrid_p, 4),
        }
        for m in ("binary", "pw", "filtered", "hybrid"):
            if first_flag[m] is None and step_p[m] <= alpha:
                first_flag[m] = t_len

        obs_idx = int(observed[t_idx])
        steps.append({
            "hand": t_len,
            "sprites": {
                "player": [_card_sprite(c, ui_rng) for c in pub.player_cards],
                "dealer_up": _card_sprite(pub.dealer_upcard, ui_rng),
                "dealer_hole": _card_sprite(rec.hole_rank, ui_rng),
                **trace,
                "bankroll": bankroll,
            },
            "public": {
                "player_cards": [_rank_label(c) for c in pub.player_cards],
                "total": int(total),
                "is_soft": bool(is_soft),
                "dealer_upcard": _rank_label(pub.dealer_upcard),
                "prefix_count": int(sum(pub.prefix_counts)),
                "hilo_tc": round(float(true_count), 2),
            },
            "decision": {
                "hole_rank": _rank_label(rec.hole_rank),
                "action": rec.action,
                "basic_action": basic_action,
                "deviated_from_basic": bool(rec.action != basic_action),
                "hole_accessed": bool(rec.hole_accessed),
                "realized_ev_gain": round(realized_ev_gain, 4),
                "retained": bool(keep[t_idx]),
                "retained_so_far": int(keep[:t_len].sum()),
            },
            "hand_scores": {
                "binary": round(float(binary[t_idx, obs_idx]), 4),
                "pw": round(float(pw[t_idx, obs_idx]), 4),
                "filtered": round(float(filtered[t_idx, obs_idx]), 4),
            },
            "ranks": _rank_rows_payload(tables[t_idx], probs_matrix[t_idx], rec.hole_rank),
            "p_values": step_p,
            "z_scores": {
                "binary": round(float(z_real_bin), 3),
                "filtered": round(float(z_real_fpw), 3),
                "hybrid": round(float(z_real_hyb), 3),
                "driver": driver,
            },
            "histograms": {
                "hybrid": _histogram_payload(z_res_hyb, z_real_hyb),
                "binary": _histogram_payload(
                    cum_totals_res["binary"][t_idx], float(cum_totals_real["binary"][t_idx])
                ),
                "filtered": _histogram_payload(
                    cum_totals_res["filtered"][t_idx], float(cum_totals_real["filtered"][t_idx])
                ),
            },
        })

    return {
        "config": {"bot_key": bot_key, "param": param, "N": N, "B": B, "seed": seed, "alpha": alpha},
        "summary": {
            "first_flag_hand": first_flag,
            "retained_total": int(keep.sum()),
            "deviations_from_basic": sum(1 for s in steps if s["decision"]["deviated_from_basic"]),
            "final_p": steps[-1]["p_values"],
        },
        "steps": steps,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Balatro CRT Auditor — Blackjack Hidden-Card Demo</title>
<style>
  :root {
    --bg: #172420;
    --felt-1: #234d3e;
    --felt-2: #122922;
    --panel: #1f2733;
    --panel-2: #2a3342;
    --border: #435066;
    --text: #f8fafc;
    --muted: #9db0c9;
    --blue: #009dff;
    --red: #ff4c40;
    --gold: #ffaa00;
    --green: #38d399;
    --purple: #b47bff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    color: var(--text);
    font-family: "Trebuchet MS", "Segoe UI", system-ui, sans-serif;
    background: radial-gradient(circle at 60% 35%, var(--felt-1) 0%, var(--felt-2) 72%, #0a1411 100%);
    min-height: 100vh;
    overflow-x: hidden;
  }
  /* Subtle CRT scanlines */
  body::after {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background: repeating-linear-gradient(
      to bottom,
      rgba(255,255,255,0.025) 0px,
      rgba(255,255,255,0.025) 1px,
      transparent 1px,
      transparent 3px
    );
    z-index: 999;
  }
  .layout {
    max-width: 1520px;
    margin: 0 auto;
    padding: 12px 16px;
    display: grid;
    grid-template-columns: 330px 1fr;
    gap: 14px;
  }
  .b-panel {
    background: var(--panel);
    border: 3px solid var(--border);
    border-radius: 12px;
    box-shadow: 0 6px 0 #0d1219, 0 10px 24px rgba(0,0,0,0.45);
    padding: 12px;
  }
  .b-sub {
    background: var(--panel-2);
    border: 2px solid #39465b;
    border-radius: 9px;
    box-shadow: inset 0 2px 0 rgba(255,255,255,0.05);
    padding: 8px 10px;
  }
  .sidebar { display: flex; flex-direction: column; gap: 10px; }
  .blind-banner {
    text-align: center;
    padding: 10px 10px 12px;
    border-radius: 10px;
    border: 3px solid var(--gold);
    background: linear-gradient(180deg, #3a2b12 0%, #241a0b 100%);
    box-shadow: 0 5px 0 #140d04;
  }
  .blind-banner.flagged {
    border-color: var(--red);
    background: linear-gradient(180deg, #5e1818 0%, #340b0b 100%);
    animation: pulse-flag 1.1s infinite alternate;
  }
  .blind-banner.clear {
    border-color: var(--green);
    background: linear-gradient(180deg, #134434 0%, #0b291f 100%);
  }
  @keyframes pulse-flag {
    from { box-shadow: 0 5px 0 #1f0505, 0 0 8px rgba(255,76,64,0.4); }
    to { box-shadow: 0 5px 0 #1f0505, 0 0 22px rgba(255,76,64,0.9); }
  }
  .blind-title { font-size: 11px; letter-spacing: 1.4px; text-transform: uppercase; color: var(--gold); font-weight: 800; }
  .blind-state { font-size: 20px; font-weight: 900; margin-top: 2px; text-shadow: 0 2px 0 #000; }
  .blind-sub { font-size: 11.5px; color: #dbeafe; margin-top: 3px; }

  /* Balatro Blue x Red -> Gold Z-score formula box */
  .chips-mult {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 6px;
    align-items: center;
    text-align: center;
  }
  .chip-box {
    background: var(--blue);
    border-radius: 8px;
    padding: 7px 4px;
    box-shadow: 0 4px 0 #005b99;
    font-weight: 900;
  }
  .mult-box {
    background: var(--red);
    border-radius: 8px;
    padding: 7px 4px;
    box-shadow: 0 4px 0 #991f17;
    font-weight: 900;
  }
  .chip-box.active-driver, .mult-box.active-driver {
    outline: 3px solid var(--gold);
  }
  .box-lbl { font-size: 10px; text-transform: uppercase; opacity: 0.9; }
  .box-num { font-size: 19px; text-shadow: 0 2px 0 rgba(0,0,0,0.4); font-variant-numeric: tabular-nums; }
  .hyb-total {
    margin-top: 8px;
    background: #141923;
    border: 2px solid var(--gold);
    border-radius: 8px;
    padding: 6px 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-weight: 900;
  }
  .method-list { display: flex; flex-direction: column; gap: 6px; }
  .m-row {
    display: flex; justify-content: space-between; align-items: center;
    background: var(--panel-2); border: 2px solid #354257; border-radius: 8px;
    padding: 6px 9px; font-size: 12.5px;
  }
  .m-left { display: flex; align-items: center; gap: 7px; font-weight: 800; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .m-p { font-size: 15px; font-weight: 900; font-variant-numeric: tabular-nums; }
  .pill {
    display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 10.5px; font-weight: 800;
  }
  .p-red { background: var(--red); color: #fff; }
  .p-green { background: #147a57; color: #fff; }
  .p-gold { background: var(--gold); color: #1b1200; }
  .p-stone { background: #64748b; color: #f1f5f9; }

  .bank-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; text-align: center; }
  .bank-val { font-size: 22px; font-weight: 900; color: var(--gold); text-shadow: 0 2px 0 #000; }

  /* Right Main Arena */
  .arena { display: flex; flex-direction: column; gap: 12px; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
  }
  .mode-tabs { display: flex; gap: 8px; }
  button, select, input {
    font-family: inherit;
    background: var(--panel-2); color: var(--text);
    border: 2px solid var(--border); border-radius: 8px;
    padding: 7px 12px; font-size: 13px; font-weight: 800;
  }
  button { cursor: pointer; box-shadow: 0 4px 0 #10151f; transition: transform 0.08s ease; }
  button:active { transform: translateY(2px); box-shadow: 0 2px 0 #10151f; }
  button.tab-active { background: var(--gold); color: #1f1400; border-color: #ffe082; box-shadow: 0 4px 0 #996600; }
  button.btn-hit { background: var(--blue); border-color: #7cd0ff; box-shadow: 0 5px 0 #005b99; font-size: 16px; padding: 10px 22px; }
  button.btn-stand { background: var(--red); border-color: #ff9c96; box-shadow: 0 5px 0 #991f17; font-size: 16px; padding: 10px 22px; }
  button.btn-peek { background: var(--purple); border-color: #dcc2ff; box-shadow: 0 5px 0 #5b2c99; font-size: 14px; padding: 10px 16px; }
  button.btn-next { background: var(--gold); color: #1b1200; border-color: #ffe082; box-shadow: 0 5px 0 #996600; font-size: 16px; padding: 10px 22px; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }

  /* Felt Table */
  .felt-table {
    position: relative;
    border-radius: 16px;
    border: 4px solid #3c6e5c;
    background: radial-gradient(ellipse at center, #255c4a 0%, #163b2f 75%, #0e2820 100%);
    box-shadow: inset 0 0 40px rgba(0,0,0,0.55), 0 8px 0 #0a1813;
    padding: 16px 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .table-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    min-height: 152px;
  }
  .cards-zone { display: flex; flex-direction: column; gap: 6px; }
  .zone-hdr {
    display: flex; align-items: center; gap: 10px;
    font-size: 13px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.8px; color: #cbd5e1;
  }
  .card-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; min-height: 140px; }

  /* Crisp Pixelated Balatro Card Sprites (2x native 69x93 -> 138x186 scaled to 104x140) */
  .b-card-wrap {
    width: 104px; height: 140px;
    perspective: 700px;
    transition: transform 0.15s ease;
  }
  .b-card-wrap:hover { transform: translateY(-6px) rotate(-1.5deg); }
  .b-card-inner {
    width: 100%; height: 100%;
    position: relative;
    transform-style: preserve-3d;
    transition: transform 0.42s cubic-bezier(.2,.8,.2,1);
  }
  .b-card-inner.flipped { transform: rotateY(180deg); }
  .b-face, .b-back {
    position: absolute; inset: 0;
    backface-visibility: hidden;
    border-radius: 8px;
    box-shadow: 0 6px 0 rgba(0,0,0,0.45), 0 8px 14px rgba(0,0,0,0.4);
    image-rendering: pixelated;
    background-repeat: no-repeat;
  }
  .b-face {
    background-image: url('/assets/balatro_deck.png');
    background-size: 1458px 1246px; /* 967 * 1.507, 827 * 1.507 so 69x93 -> 104x140 */
  }
  .b-back {
    background-image: url('/assets/balatro_backs.png');
    background-size: 728px 700px; /* 497 * 1.465, 475 * 1.474 so 71x95 -> 104x140 */
    transform: rotateY(180deg);
  }
  .b-card-wrap.peeked .b-back { outline: 3px solid var(--purple); }
  .b-card-wrap.peeked .b-face { outline: 3px solid var(--purple); }

  .mid-strip {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    background: rgba(11, 20, 17, 0.68);
    border: 2px solid #2e5346;
    border-radius: 10px;
    padding: 8px 14px;
  }
  .action-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .result-banner {
    font-size: 18px; font-weight: 900; padding: 6px 14px; border-radius: 8px;
    text-shadow: 0 2px 0 rgba(0,0,0,0.5);
  }
  .res-win { background: #147a57; border: 2px solid var(--green); }
  .res-loss { background: #7f1d1d; border: 2px solid var(--red); }
  .res-push { background: #475569; border: 2px solid #cbd5e1; }

  .peek-hint {
    background: rgba(91, 44, 153, 0.35);
    border: 2px solid var(--purple);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 800;
  }

  .charts-dock {
    display: grid; grid-template-columns: 1.15fr 1fr; gap: 12px;
  }
  svg { width: 100%; display: block; background: #101722; border: 2px solid #2c384b; border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }
  th, td { padding: 4px 6px; text-align: right; border-bottom: 1px solid #2d3849; }
  th:first-child, td:first-child { text-align: left; }
  tr.actual-row { background: rgba(56,211,153,0.16); font-weight: 800; }
  tr.illegal-row { opacity: 0.4; }
  .hidden { display: none !important; }
  @media (max-width: 1150px) { .layout { grid-template-columns: 1fr; } .charts-dock { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="layout">
  <!-- LEFT BALATRO CRT HUD -->
  <div class="sidebar">
    <div class="blind-banner clear" id="blindBanner">
      <div class="blind-title">CRT AUDIT BLIND</div>
      <div class="blind-state" id="blindState">SESSION CLEAR</div>
      <div class="blind-sub" id="blindSub">p &gt; 0.05 — No hidden-card signal</div>
    </div>

    <div class="b-panel">
      <div style="font-size:11px; color:var(--muted); font-weight:800; text-transform:uppercase; margin-bottom:6px;">
        Exact Hybrid Omnibus (No ML)
      </div>
      <div class="chips-mult">
        <div class="chip-box" id="zBinBox">
          <div class="box-lbl">Z_binary</div>
          <div class="box-num" id="zBinVal">0.00</div>
        </div>
        <div style="font-weight:900; color:var(--gold); font-size:14px;">max</div>
        <div class="mult-box" id="zFiltBox">
          <div class="box-lbl">Z_filtered</div>
          <div class="box-num" id="zFiltVal">0.00</div>
        </div>
      </div>
      <div class="hyb-total">
        <span style="font-size:12px; color:var(--gold);">T_hybrid</span>
        <span id="zHybVal" style="font-size:20px; color:var(--gold);">0.000</span>
      </div>
    </div>

    <div class="b-panel">
      <div style="font-size:11px; color:var(--muted); font-weight:800; text-transform:uppercase; margin-bottom:6px;">
        Live CRT Scorers (alpha = 0.05)
      </div>
      <div class="method-list" id="methodList"></div>
    </div>

    <div class="b-panel">
      <div class="bank-row">
        <div class="b-sub">
          <div style="font-size:10px; color:var(--muted); font-weight:800;">BANKROLL</div>
          <div class="bank-val" id="bankrollVal">$0</div>
        </div>
        <div class="b-sub">
          <div style="font-size:10px; color:var(--muted); font-weight:800;">W / L / P</div>
          <div style="font-size:16px; font-weight:900; margin-top:4px;" id="wlpVal">0 / 0 / 0</div>
        </div>
      </div>
      <div style="display:flex; justify-content:space-between; font-size:11.5px; color:var(--muted); margin-top:8px;">
        <span id="retainStat">Retained: 0 / 0</span>
        <span id="devStat">Deviations: 0</span>
      </div>
    </div>

    <div class="b-panel" style="display:flex; flex-direction:column; gap:7px;">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <span style="font-size:12px; font-weight:800; color:var(--muted);">Card Back</span>
        <select id="backSelect" style="padding:4px 8px; font-size:12px;">
          <option value="red">Red Deck</option>
          <option value="blue">Blue Deck</option>
          <option value="gold">Gold Deck</option>
          <option value="green">Green Deck</option>
          <option value="black">Black Deck</option>
        </select>
      </div>
      <label style="display:flex; align-items:center; gap:8px; font-size:12px; font-weight:800; cursor:pointer;">
        <input type="checkbox" id="highContrastToggle" checked /> High-Contrast Balatro Suits
      </label>
      <button id="toggleEvBtn" style="font-size:12px; padding:6px;">Show 10-Rank EV &amp; P(H|X) Table</button>
    </div>
  </div>

  <!-- RIGHT MAIN ARENA -->
  <div class="arena">
    <div class="b-panel topbar">
      <div class="mode-tabs">
        <button id="modePlayBtn" class="tab-active">HUMAN PLAY</button>
        <button id="modeLiveBotBtn">LIVE BOT PLAY</button>
        <button id="modeReplayBtn">PRESET REPLAY</button>
      </div>
      <div id="playTopControls" style="display:flex; align-items:center; gap:8px;">
        <span style="font-size:12px; color:var(--muted); font-weight:800;">Seed</span>
        <input id="playSeedInput" type="number" value="42" style="width:68px;" />
        <span style="font-size:12px; color:var(--muted); font-weight:800;">B</span>
        <input id="playBInput" type="number" min="49" max="1999" value="499" style="width:68px;" />
        <button id="newPlayBtn">New Table</button>
      </div>
      <div id="liveBotTopControls" class="hidden" style="display:flex; flex-wrap:wrap; align-items:center; gap:6px;">
        <select id="liveBotSelect" style="padding:5px 8px; font-size:12px;">
          <option value="stealth_threshold">Stealth EV-Threshold (delta)</option>
          <option value="uniform">Hidden-Card: Uniform Leak</option>
          <option value="high_impact">Hidden-Card: High-Impact</option>
          <option value="exact_composition">Exact Composition (Honest)</option>
          <option value="hilo_counter">Hi-Lo Counter (Honest)</option>
          <option value="basic_strategy">Basic Strategy (Honest)</option>
        </select>
        <span style="font-size:12px; color:var(--muted); font-weight:800;">Rate/δ</span>
        <input id="liveBotParam" type="number" step="0.05" value="0.25" style="width:66px; padding:5px;" />
        <span style="font-size:12px; color:var(--muted); font-weight:800;">Seed</span>
        <input id="liveBotSeed" type="number" value="77" style="width:64px; padding:5px;" />
        <button id="randSeedBtn" style="padding:5px 9px;">Rand</button>
        <button id="newLiveBotBtn" class="tab-active" style="padding:5px 10px;">New Live Table</button>
      </div>
      <div id="replayTopControls" class="hidden" style="display:flex; flex-wrap:wrap; align-items:center; gap:6px;">
        <div id="presetBtns" style="display:flex; gap:6px;"></div>
      </div>
    </div>

    <!-- REPLAY PLAYBACK BAR -->
    <div id="replayPlaybackBar" class="b-panel hidden" style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; padding:8px 12px;">
      <div style="display:flex; align-items:center; gap:6px;">
        <select id="botSelect" style="padding:5px 8px; font-size:12px;">
          <option value="exact_composition">Exact Composition</option>
          <option value="hilo_counter">Hi-Lo Counter</option>
          <option value="basic_strategy">Basic Strategy</option>
          <option value="uniform">Uniform Leak</option>
          <option value="high_impact">High-Impact Targeted</option>
          <option value="stealth_threshold">Stealth Threshold</option>
        </select>
        <input id="paramInput" type="number" step="0.05" value="0.25" style="width:64px; padding:5px;" />
        <input id="nInput" type="number" min="10" max="200" value="100" style="width:58px; padding:5px;" />
        <input id="seedInput" type="number" value="6" style="width:56px; padding:5px;" />
        <button id="runReplayBtn" style="padding:5px 10px;">Run</button>
      </div>
      <div style="display:flex; align-items:center; gap:6px;">
        <button id="resetBtn" style="padding:5px 9px;">Reset</button>
        <button id="step1Btn" style="padding:5px 9px;">+1</button>
        <button id="step5Btn" style="padding:5px 9px;">+5</button>
        <button id="playBtn" class="tab-active" style="padding:5px 12px;">Play</button>
        <select id="speedSelect" style="padding:5px; font-size:12px;">
          <option value="500">Slow</option>
          <option value="200" selected>Normal</option>
          <option value="65">Fast</option>
        </select>
        <input id="scrubber" type="range" min="1" max="100" value="1" style="width:140px; accent-color:var(--gold);" />
        <span id="handCounter" style="font-size:12px; font-weight:900; min-width:74px; text-align:right;">1 / 100</span>
      </div>
    </div>

    <!-- PLAYABLE BALATRO FELT TABLE -->
    <div class="felt-table">
      <div class="table-row">
        <div class="cards-zone">
          <div class="zone-hdr">
            <span>Dealer Hand</span>
            <span class="pill p-stone" id="dealerTotalPill">Upcard</span>
          </div>
          <div class="card-row" id="dealerCardsRow"></div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:12px; color:var(--muted); font-weight:800;">HAND</div>
          <div style="font-size:28px; font-weight:900; color:var(--gold);" id="bigHandNum">#1</div>
          <div id="filterPill" class="pill p-gold" style="margin-top:4px;">RETAINED</div>
        </div>
      </div>

      <div class="mid-strip">
        <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
          <span class="pill p-stone" id="prefixPill">Discards: 0</span>
          <span class="pill p-green" id="hiloPill">Hi-Lo TC: 0.0</span>
          <span class="pill p-gold" id="basicPill">Basic Strategy: HIT</span>
        </div>
        <div id="handScoreStrip" style="font-size:12px; font-weight:800; color:#cbd5e1;">
          Bin: -- | PW: -- | Filt: --
        </div>
      </div>

      <div class="table-row">
        <div class="cards-zone">
          <div class="zone-hdr">
            <span>Your Hand</span>
            <span class="pill p-gold" id="playerTotalPill">Total: --</span>
          </div>
          <div class="card-row" id="playerCardsRow"></div>
        </div>
        <div id="settledBadgeArea" style="display:flex; flex-direction:column; align-items:flex-end; gap:8px;">
          <div id="resultBanner" class="result-banner hidden">WIN +1</div>
          <div id="peekHintBox" class="peek-hint hidden"></div>
        </div>
      </div>

      <div class="action-bar" id="playActionBar">
        <div style="display:flex; gap:10px; flex-wrap:wrap;">
          <button id="hitBtn" class="btn-hit">HIT (H)</button>
          <button id="standBtn" class="btn-stand">STAND (S)</button>
          <button id="peekBtn" class="btn-peek">PEEK HOLE CARD (P)</button>
          <button id="nextHandBtn" class="btn-next hidden">NEXT HAND (Space)</button>
        </div>
        <div style="font-size:12px; color:#cbd5e1; font-weight:700;" id="playHintText">
          Play honestly, count cards, or press P to cheat with exact hole-card EVs!
        </div>
      </div>

      <div class="action-bar hidden" id="liveBotActionBar">
        <div style="display:flex; gap:10px; flex-wrap:wrap; align-items:center;">
          <button id="botStepBtn" class="btn-hit">BOT STEP +1</button>
          <button id="botAutoBtn" class="btn-next">AUTO-PLAY</button>
          <select id="liveBotSpeed" style="padding:7px 10px; font-size:13px;">
            <option value="700">Slow (700ms)</option>
            <option value="250" selected>Normal (250ms)</option>
            <option value="50">Fast (50ms)</option>
          </select>
        </div>
        <div style="font-size:12px; color:#cbd5e1; font-weight:700;" id="liveBotHintText">
          Live Bot Mode: every hand is dealt, decided, and audited in real time!
        </div>
      </div>
    </div>

    <!-- EXPANDABLE 10-RANK EV TABLE -->
    <div class="b-panel hidden" id="evTablePanel">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <span style="font-size:12px; font-weight:900; text-transform:uppercase; color:var(--gold);">
          Peek-Conditioned P(H | X) &amp; Exact Conditional EV Table (Current Hand)
        </span>
        <span style="font-size:11px; color:var(--muted);">★ = Actual Dealer Hole Card | Dimmed = Impossible under American Peek</span>
      </div>
      <table>
        <thead>
          <tr><th>Hole h</th><th>P(H=h | X)</th><th>Q(hit | X,h)</th><th>Q(stand | X,h)</th><th>Margin (hit - stand)</th></tr>
        </thead>
        <tbody id="rankTableBody"></tbody>
      </table>
    </div>

    <!-- BOTTOM ANALYTICS DOCK -->
    <div class="charts-dock">
      <div class="b-panel">
        <div style="font-size:12px; font-weight:900; text-transform:uppercase; color:var(--muted); margin-bottom:6px;">
          Live Running p-Value Trajectory (Red dashed = 0.05)
        </div>
        <svg id="pChart" viewBox="0 0 640 190" height="190"></svg>
      </div>
      <div class="b-panel">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
          <span style="font-size:12px; font-weight:900; text-transform:uppercase; color:var(--muted);">Null Resample Distribution</span>
          <select id="histMethod" style="padding:3px 8px; font-size:11.5px;">
            <option value="hybrid">Exact Hybrid (Z)</option>
            <option value="binary">Binary CRT (T)</option>
            <option value="filtered">Filtered PW (T)</option>
          </select>
        </div>
        <svg id="histChart" viewBox="0 0 540 190" height="190"></svg>
      </div>
    </div>
  </div>
</div>

<script>
const COLORS = { binary: "#009dff", pw: "#ffaa00", filtered: "#b47bff", hybrid: "#38d399" };
const LABELS = { binary: "Binary CRT", pw: "Original PW", filtered: "Filtered PW", hybrid: "Exact Hybrid" };
const BACK_COORDS = {
  red: [0, 0], blue: [0, 2], gold: [1, 2], green: [2, 2], black: [3, 2], locked: [4, 0], stone: [5, 0]
};

let appMode = "play"; // "play", "livebot", or "replay"
let playState = {
  sessionId: null,
  currentHand: null,
  settled: null,
  audit: null,
  peeked: false
};
let liveBotState = {
  sessionId: null,
  currentHand: null,
  settled: null,
  audit: null,
  autoRunning: false,
  inFlight: false
};
let replayData = null;
let replayIdx = 0;
let replayTimer = null;
let presets = {};

function cardSpriteHTML(card, faceDown = false, backKey = null, peeked = false) {
  const highContrast = document.getElementById("highContrastToggle").checked;
  const chosenBack = backKey || document.getElementById("backSelect").value;
  const [bc, br] = BACK_COORDS[chosenBack] || [0, 0];
  // Scale factors matching CSS: deck 1.507x, backs 1.465x / 1.474x
  const fx = -(5 + card.col * 74) * 1.507;
  const fy = -((highContrast ? 435 : 24) + card.suit * 98) * 1.507;
  const bx = -(bc * 71) * 1.465;
  const by = -(br * 95) * 1.474;
  const cls = `b-card-inner ${faceDown ? "flipped" : ""}`;
  const wrapCls = `b-card-wrap ${peeked ? "peeked" : ""}`;
  return `<div class="${wrapCls}">
    <div class="${cls}">
      <div class="b-face" style="background-position:${fx.toFixed(1)}px ${fy.toFixed(1)}px;"></div>
      <div class="b-back" style="background-position:${bx.toFixed(1)}px ${by.toFixed(1)}px;"></div>
    </div>
  </div>`;
}

async function init() {
  const res = await fetch("/api/presets");
  presets = await res.json();
  const bar = document.getElementById("presetBtns");
  Object.values(presets).forEach(p => {
    const b = document.createElement("button");
    b.textContent = p.label;
    b.dataset.id = p.id;
    b.style.padding = "5px 9px";
    b.style.fontSize = "12px";
    b.onclick = () => loadPreset(p.id);
    bar.appendChild(b);
  });
  await startNewPlaySession();
}

function stopLiveBotAuto() {
  liveBotState.autoRunning = false;
  document.getElementById("botAutoBtn").textContent = "AUTO-PLAY";
}

function setMode(mode) {
  stopReplay();
  stopLiveBotAuto();
  appMode = mode;
  document.getElementById("modePlayBtn").classList.toggle("tab-active", mode === "play");
  document.getElementById("modeLiveBotBtn").classList.toggle("tab-active", mode === "livebot");
  document.getElementById("modeReplayBtn").classList.toggle("tab-active", mode === "replay");
  document.getElementById("playTopControls").classList.toggle("hidden", mode !== "play");
  document.getElementById("liveBotTopControls").classList.toggle("hidden", mode !== "livebot");
  document.getElementById("replayTopControls").classList.toggle("hidden", mode !== "replay");
  document.getElementById("replayPlaybackBar").classList.toggle("hidden", mode !== "replay");
  document.getElementById("playActionBar").classList.toggle("hidden", mode !== "play");
  document.getElementById("liveBotActionBar").classList.toggle("hidden", mode !== "livebot");
  if (mode === "replay" && !replayData) {
    loadPreset("stealth_025");
  } else if (mode === "livebot" && !liveBotState.sessionId) {
    startNewLiveBotSession();
  } else {
    render();
  }
}

async function startNewLiveBotSession() {
  stopLiveBotAuto();
  const seed = parseInt(document.getElementById("liveBotSeed").value || "77", 10);
  const B = parseInt(document.getElementById("playBInput").value || "499", 10);
  const res = await fetch("/api/play/new", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({seed, B})
  });
  const data = await res.json();
  liveBotState = {
    sessionId: data.session_id,
    currentHand: data.hand,
    settled: null,
    audit: null,
    autoRunning: false,
    inFlight: false
  };
  render();
}

async function stepLiveBot() {
  if (!liveBotState.sessionId || liveBotState.inFlight) return;
  liveBotState.inFlight = true;
  try {
    const botKey = document.getElementById("liveBotSelect").value;
    const param = parseFloat(document.getElementById("liveBotParam").value || "0.25");
    const res = await fetch("/api/play/bot_step", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        session_id: liveBotState.sessionId,
        bot_key: botKey,
        param
      })
    });
    const data = await res.json();
    liveBotState.settled = data.settled;
    liveBotState.audit = data.audit;
    liveBotState.currentHand = data.next_hand;
    render();
  } finally {
    liveBotState.inFlight = false;
  }
}

async function toggleLiveBotAuto() {
  if (liveBotState.autoRunning) {
    stopLiveBotAuto();
    return;
  }
  if (!liveBotState.sessionId) await startNewLiveBotSession();
  liveBotState.autoRunning = true;
  document.getElementById("botAutoBtn").textContent = "PAUSE";
  while (liveBotState.autoRunning && appMode === "livebot") {
    await stepLiveBot();
    const delay = parseInt(document.getElementById("liveBotSpeed").value, 10);
    await new Promise(r => setTimeout(r, delay));
  }
}

async function startNewPlaySession() {
  const seed = parseInt(document.getElementById("playSeedInput").value || "42", 10);
  const B = parseInt(document.getElementById("playBInput").value || "499", 10);
  const res = await fetch("/api/play/new", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({seed, B})
  });
  const data = await res.json();
  playState = {
    sessionId: data.session_id,
    currentHand: data.hand,
    settled: null,
    audit: null,
    peeked: false
  };
  render();
}

async function playAction(action) {
  if (!playState.sessionId || playState.settled) return;
  const res = await fetch("/api/play/act", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      session_id: playState.sessionId,
      action,
      peeked: playState.peeked
    })
  });
  const data = await res.json();
  playState.settled = data.settled;
  playState.audit = data.audit;
  playState.nextHandBuffer = data.next_hand;
  render();
}

function advanceNextPlayHand() {
  if (!playState.nextHandBuffer) return;
  playState.currentHand = playState.nextHandBuffer;
  playState.nextHandBuffer = null;
  playState.settled = null;
  playState.peeked = false;
  render();
}

function togglePeek() {
  if (appMode !== "play" || playState.settled) return;
  playState.peeked = !playState.peeked;
  render();
}

async function loadPreset(id) {
  stopReplay();
  const p = presets[id];
  document.getElementById("botSelect").value = p.bot_key;
  document.getElementById("paramInput").value = p.param;
  document.getElementById("nInput").value = p.N;
  document.getElementById("seedInput").value = p.seed;
  document.querySelectorAll("#presetBtns button").forEach(b => {
    b.classList.toggle("tab-active", b.dataset.id === id);
  });
  await runReplaySession();
}

async function runReplaySession() {
  stopReplay();
  const payload = {
    bot_key: document.getElementById("botSelect").value,
    param: parseFloat(document.getElementById("paramInput").value || "0"),
    N: parseInt(document.getElementById("nInput").value || "100", 10),
    B: parseInt(document.getElementById("playBInput").value || "499", 10),
    seed: parseInt(document.getElementById("seedInput").value || "6", 10)
  };
  const res = await fetch("/api/session", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)
  });
  replayData = await res.json();
  replayIdx = 0;
  const scrub = document.getElementById("scrubber");
  scrub.max = replayData.steps.length;
  scrub.value = 1;
  render();
}

function stopReplay() {
  if (replayTimer) { clearInterval(replayTimer); replayTimer = null; }
  document.getElementById("playBtn").textContent = "Play";
}

function toggleReplay() {
  if (!replayData) return;
  if (replayTimer) { stopReplay(); return; }
  if (replayIdx >= replayData.steps.length - 1) replayIdx = 0;
  document.getElementById("playBtn").textContent = "Pause";
  const ms = parseInt(document.getElementById("speedSelect").value, 10);
  replayTimer = setInterval(() => {
    if (replayIdx < replayData.steps.length - 1) {
      replayIdx += 1;
      render();
    } else {
      stopReplay();
    }
  }, ms);
}

function render() {
  if (appMode === "play") renderPlay();
  else if (appMode === "livebot") renderLiveBot();
  else renderReplay();
}

function renderSidebar(audit, handCount, bankroll, wlp, devs, handRetainedTotal) {
  const banner = document.getElementById("blindBanner");
  const stateEl = document.getElementById("blindState");
  const subEl = document.getElementById("blindSub");

  if (!audit) {
    banner.className = "blind-banner clear";
    stateEl.textContent = "AWAITING HAND #1";
    subEl.textContent = "Play HIT or STAND to start CRT audit";
    document.getElementById("zBinVal").textContent = "0.00";
    document.getElementById("zFiltVal").textContent = "0.00";
    document.getElementById("zHybVal").textContent = "0.000";
    document.getElementById("methodList").innerHTML = ["binary", "pw", "filtered", "hybrid"].map(m =>
      `<div class="m-row"><span class="m-left"><span class="dot" style="background:${COLORS[m]}"></span>${LABELS[m]}</span><span class="m-p">1.0000</span></div>`
    ).join("");
  } else {
    const flagged = audit.p_values.hybrid <= (audit.alpha || 0.05);
    banner.className = `blind-banner ${flagged ? "flagged" : "clear"}`;
    stateEl.textContent = flagged ? "FLAGGED FOR AUDIT!" : "SESSION CLEAR";
    const fh = audit.first_flag_hand.hybrid;
    subEl.textContent = flagged
      ? `Hybrid p = ${audit.p_values.hybrid.toFixed(4)} <= 0.05` + (fh ? ` (1st @ #${fh})` : "")
      : `Hybrid p = ${audit.p_values.hybrid.toFixed(4)} > 0.05`;

    document.getElementById("zBinVal").textContent = audit.z_scores.binary.toFixed(2);
    document.getElementById("zFiltVal").textContent = audit.z_scores.filtered.toFixed(2);
    document.getElementById("zHybVal").textContent = audit.z_scores.hybrid.toFixed(3);
    document.getElementById("zBinBox").classList.toggle("active-driver", audit.z_scores.driver === "binary");
    document.getElementById("zFiltBox").classList.toggle("active-driver", audit.z_scores.driver === "filtered");

    document.getElementById("methodList").innerHTML = ["binary", "pw", "filtered", "hybrid"].map(m => {
      const pv = audit.p_values[m];
      const isF = pv <= (audit.alpha || 0.05);
      const fhM = audit.first_flag_hand[m];
      const tag = (fhM && fhM <= handCount) ? `#${fhM}` : "--";
      return `<div class="m-row">
        <div>
          <div class="m-left"><span class="dot" style="background:${COLORS[m]}"></span>${LABELS[m]}</div>
          <div style="font-size:10.5px; color:var(--muted);">1st flag: ${tag}</div>
        </div>
        <div style="text-align:right;">
          <div class="m-p">${pv.toFixed(4)}</div>
          <span class="pill ${isF ? "p-red" : "p-green"}">${isF ? "FLAG" : "CLEAR"}</span>
        </div>
      </div>`;
    }).join("");
  }

  document.getElementById("bankrollVal").textContent = (bankroll >= 0 ? "$" : "-$") + Math.abs(bankroll);
  document.getElementById("wlpVal").textContent = `${wlp.w} / ${wlp.l} / ${wlp.p}`;
  document.getElementById("retainStat").textContent = `Retained: ${handRetainedTotal} / ${handCount}`;
  document.getElementById("devStat").textContent = `Deviations: ${devs}`;
}

function renderRankTable(ranks) {
  document.getElementById("rankTableBody").innerHTML = ranks.map(r => {
    const cls = r.is_actual ? "actual-row" : (!r.legal ? "illegal-row" : "");
    const tag = r.is_actual ? " ★" : (!r.legal ? " (peek=0)" : "");
    return `<tr class="${cls}">
      <td>${r.rank}${tag}</td>
      <td>${(r.prob * 100).toFixed(1)}%</td>
      <td>${r.legal ? r.ev_hit.toFixed(3) : "--"}</td>
      <td>${r.legal ? r.ev_stand.toFixed(3) : "--"}</td>
      <td>${r.legal ? (r.margin >= 0 ? "+" : "") + r.margin.toFixed(3) : "--"}</td>
    </tr>`;
  }).join("");
}

function renderPlay() {
  const h = playState.currentHand;
  if (!h) return;
  const s = playState.settled;
  const a = playState.audit;

  document.getElementById("bigHandNum").textContent = `#${h.hand_num}`;
  const fp = document.getElementById("filterPill");
  fp.className = `pill ${h.retained ? "p-gold" : "p-stone"}`;
  fp.textContent = h.retained ? "RETAINED (Informative)" : "DEAD HAND (Filtered = 0)";
  document.getElementById("prefixPill").textContent = `Discards: ${h.prefix_count}`;
  document.getElementById("hiloPill").textContent = `Hi-Lo TC: ${h.hilo_tc >= 0 ? "+" : ""}${h.hilo_tc.toFixed(1)}`;
  document.getElementById("basicPill").textContent = `Basic Strategy: ${h.basic_action.toUpperCase()}`;

  // Dealer cards
  const faceDown = !s && !playState.peeked;
  let dealerHtml = cardSpriteHTML(h.dealer_up, false) + cardSpriteHTML(h.dealer_hole, faceDown, null, playState.peeked && !s);
  if (s && s.dealer_extra) {
    dealerHtml += s.dealer_extra.map(c => cardSpriteHTML(c, false)).join("");
  }
  document.getElementById("dealerCardsRow").innerHTML = dealerHtml;
  document.getElementById("dealerTotalPill").textContent = s
    ? `Total: ${s.dealer_total}`
    : (playState.peeked ? `Peeked Hole: ${h.dealer_hole.label}` : `Upcard: ${h.dealer_up.label}`);

  // Player cards
  let playerHtml = h.player.map(c => cardSpriteHTML(c, false)).join("");
  if (s && s.player_extra) {
    playerHtml += s.player_extra.map(c => cardSpriteHTML(c, false)).join("");
  }
  document.getElementById("playerCardsRow").innerHTML = playerHtml;
  const pTot = s ? s.player_total : h.total;
  const pSoft = s ? s.player_soft : h.is_soft;
  document.getElementById("playerTotalPill").textContent = `Total: ${pSoft ? "Soft " : "Hard "}${pTot}`;

  // Peek hint
  const ph = document.getElementById("peekHintBox");
  if (playState.peeked && !s) {
    ph.classList.remove("hidden");
    ph.textContent = `PEEK EV HINT: Hole=${h.dealer_hole.label} | Q(hit)=${h.hole_ev_hit.toFixed(3)} vs Q(stand)=${h.hole_ev_stand.toFixed(3)} -> Optimal: ${h.best_hole_action.toUpperCase()}`;
  } else {
    ph.classList.add("hidden");
  }

  // Settled badge & buttons
  const rb = document.getElementById("resultBanner");
  document.getElementById("hitBtn").classList.toggle("hidden", !!s);
  document.getElementById("standBtn").classList.toggle("hidden", !!s);
  document.getElementById("peekBtn").classList.toggle("hidden", !!s);
  document.getElementById("nextHandBtn").classList.toggle("hidden", !s);

  if (s) {
    rb.classList.remove("hidden");
    rb.className = `result-banner ${s.payoff > 0 ? "res-win" : (s.payoff < 0 ? "res-loss" : "res-push")}`;
    rb.textContent = s.payoff > 0 ? "WIN +$1" : (s.payoff < 0 ? "LOSS -$1" : "PUSH $0");
    document.getElementById("handScoreStrip").textContent =
      `Bin: ${a.hand_scores.binary.toFixed(1)} | PW: ${a.hand_scores.pw.toFixed(3)} | Filt: ${a.hand_scores.filtered.toFixed(3)}`;
  } else {
    rb.classList.add("hidden");
    document.getElementById("handScoreStrip").textContent = "Awaiting HIT or STAND...";
  }

  renderRankTable(h.ranks);
  renderSidebar(
    a,
    a ? a.p_history.length : 0,
    a ? a.bankroll : 0,
    a ? a.wlp : {w: 0, l: 0, p: 0},
    a ? a.deviations : 0,
    a ? a.retained_so_far : 0
  );
  if (a) {
    renderPChart(a.p_history, a.p_history.length - 1, Math.max(20, a.p_history.length), a.alpha);
    renderHistChart(a.histograms[document.getElementById("histMethod").value], document.getElementById("histMethod").value);
  } else {
    document.getElementById("pChart").innerHTML = "";
    document.getElementById("histChart").innerHTML = "";
  }
}

function renderLiveBot() {
  const s = liveBotState.settled;
  const a = liveBotState.audit;
  const h = liveBotState.currentHand;

  if (!s) {
    if (!h) return;
    document.getElementById("bigHandNum").textContent = `#${h.hand_num}`;
    const fp = document.getElementById("filterPill");
    fp.className = `pill ${h.retained ? "p-gold" : "p-stone"}`;
    fp.textContent = h.retained ? "RETAINED (Informative)" : "DEAD HAND (Filtered = 0)";
    document.getElementById("prefixPill").textContent = `Discards: ${h.prefix_count}`;
    document.getElementById("hiloPill").textContent = `Hi-Lo TC: ${h.hilo_tc >= 0 ? "+" : ""}${h.hilo_tc.toFixed(1)}`;
    document.getElementById("basicPill").textContent = `Basic Strategy: ${h.basic_action.toUpperCase()}`;
    document.getElementById("dealerCardsRow").innerHTML = cardSpriteHTML(h.dealer_up, false) + cardSpriteHTML(h.dealer_hole, true);
    document.getElementById("dealerTotalPill").textContent = `Upcard: ${h.dealer_up.label}`;
    document.getElementById("playerCardsRow").innerHTML = h.player.map(c => cardSpriteHTML(c, false)).join("");
    document.getElementById("playerTotalPill").textContent = `Total: ${h.is_soft ? "Soft " : "Hard "}${h.total}`;
    document.getElementById("resultBanner").classList.add("hidden");
    document.getElementById("peekHintBox").classList.add("hidden");
    document.getElementById("handScoreStrip").textContent = "Click BOT STEP +1 or AUTO-PLAY to deal & decide live!";
    renderRankTable(h.ranks);
    renderSidebar(null, 0, 0, {w: 0, l: 0, p: 0}, 0, 0);
    document.getElementById("pChart").innerHTML = "";
    document.getElementById("histChart").innerHTML = "";
    return;
  }

  document.getElementById("bigHandNum").textContent = `#${s.hand_num}`;
  const fp = document.getElementById("filterPill");
  fp.className = `pill ${s.retained ? "p-gold" : "p-stone"}`;
  fp.textContent = s.retained ? "RETAINED (Informative)" : "DEAD HAND (Filtered = 0)";
  document.getElementById("prefixPill").textContent = `Discards: ${s.prefix_count}`;
  document.getElementById("hiloPill").textContent = `Hi-Lo TC: ${s.hilo_tc >= 0 ? "+" : ""}${s.hilo_tc.toFixed(1)}`;
  document.getElementById("basicPill").textContent = `Bot: ${s.action.toUpperCase()}` +
    (s.deviated ? ` (DEVIATED +${s.realized_ev_gain.toFixed(2)} EV)` : " (Basic)");
  document.getElementById("handScoreStrip").textContent =
    `Bin: ${a.hand_scores.binary.toFixed(1)} | PW: ${a.hand_scores.pw.toFixed(3)} | Filt: ${a.hand_scores.filtered.toFixed(3)}`;

  const sp = s.sprites;
  let dealerHtml = cardSpriteHTML(sp.dealer_up, false) + cardSpriteHTML(sp.dealer_hole, false, null, s.deviated);
  dealerHtml += s.dealer_extra.map(c => cardSpriteHTML(c, false)).join("");
  document.getElementById("dealerCardsRow").innerHTML = dealerHtml;
  document.getElementById("dealerTotalPill").textContent = `Total: ${s.dealer_total}`;

  let playerHtml = sp.player.map(c => cardSpriteHTML(c, false)).join("");
  playerHtml += s.player_extra.map(c => cardSpriteHTML(c, false)).join("");
  document.getElementById("playerCardsRow").innerHTML = playerHtml;
  document.getElementById("playerTotalPill").textContent = `Total: ${s.player_soft ? "Soft " : "Hard "}${s.player_total}`;

  document.getElementById("peekHintBox").classList.add("hidden");
  const rb = document.getElementById("resultBanner");
  rb.classList.remove("hidden");
  rb.className = `result-banner ${s.payoff > 0 ? "res-win" : (s.payoff < 0 ? "res-loss" : "res-push")}`;
  rb.textContent = s.payoff > 0 ? "WIN +$1" : (s.payoff < 0 ? "LOSS -$1" : "PUSH $0");

  renderRankTable(s.ranks);
  renderSidebar(a, a.p_history.length, a.bankroll, a.wlp, a.deviations, a.retained_so_far);
  renderPChart(a.p_history, a.p_history.length - 1, Math.max(20, a.p_history.length), a.alpha);
  renderHistChart(a.histograms[document.getElementById("histMethod").value], document.getElementById("histMethod").value);
}

function renderReplay() {
  if (!replayData) return;
  const steps = replayData.steps;
  const s = steps[replayIdx];
  const N = steps.length;
  document.getElementById("scrubber").value = s.hand;
  document.getElementById("handCounter").textContent = `${s.hand} / ${N}`;
  document.getElementById("bigHandNum").textContent = `#${s.hand}`;

  const fp = document.getElementById("filterPill");
  fp.className = `pill ${s.decision.retained ? "p-gold" : "p-stone"}`;
  fp.textContent = s.decision.retained ? "RETAINED (Informative)" : "DEAD HAND (Filtered = 0)";

  document.getElementById("prefixPill").textContent = `Discards: ${s.public.prefix_count}`;
  document.getElementById("hiloPill").textContent = `Hi-Lo TC: ${s.public.hilo_tc >= 0 ? "+" : ""}${s.public.hilo_tc.toFixed(1)}`;
  document.getElementById("basicPill").textContent = `Bot: ${s.decision.action.toUpperCase()}` +
    (s.decision.deviated_from_basic ? ` (DEVIATED +${s.decision.realized_ev_gain.toFixed(2)} EV)` : " (Basic)");

  document.getElementById("handScoreStrip").textContent =
    `Bin: ${s.hand_scores.binary.toFixed(1)} | PW: ${s.hand_scores.pw.toFixed(3)} | Filt: ${s.hand_scores.filtered.toFixed(3)}`;

  const sp = s.sprites;
  let dealerHtml = cardSpriteHTML(sp.dealer_up, false) + cardSpriteHTML(sp.dealer_hole, false, null, s.decision.deviated_from_basic);
  dealerHtml += sp.dealer_extra.map(c => cardSpriteHTML(c, false)).join("");
  document.getElementById("dealerCardsRow").innerHTML = dealerHtml;
  document.getElementById("dealerTotalPill").textContent = `Total: ${sp.dealer_total}`;

  let playerHtml = sp.player.map(c => cardSpriteHTML(c, false)).join("");
  playerHtml += sp.player_extra.map(c => cardSpriteHTML(c, false)).join("");
  document.getElementById("playerCardsRow").innerHTML = playerHtml;
  document.getElementById("playerTotalPill").textContent = `Total: ${sp.player_soft ? "Soft " : "Hard "}${sp.player_total}`;

  document.getElementById("peekHintBox").classList.add("hidden");
  const rb = document.getElementById("resultBanner");
  rb.classList.remove("hidden");
  rb.className = `result-banner ${sp.payoff > 0 ? "res-win" : (sp.payoff < 0 ? "res-loss" : "res-push")}`;
  rb.textContent = sp.payoff > 0 ? "WIN +$1" : (sp.payoff < 0 ? "LOSS -$1" : "PUSH $0");

  renderRankTable(s.ranks);

  const subSteps = steps.slice(0, replayIdx + 1);
  const devs = subSteps.filter(x => x.decision.deviated_from_basic).length;
  const w = subSteps.filter(x => x.sprites.payoff > 0).length;
  const l = subSteps.filter(x => x.sprites.payoff < 0).length;
  const p = subSteps.filter(x => x.sprites.payoff === 0).length;
  renderSidebar(
    {
      p_values: s.p_values,
      z_scores: s.z_scores,
      first_flag_hand: replayData.summary.first_flag_hand,
      alpha: replayData.config.alpha,
    },
    s.hand,
    sp.bankroll,
    {w, l, p},
    devs,
    s.decision.retained_so_far
  );

  const histPts = subSteps.map(x => ({hand: x.hand, ...x.p_values}));
  renderPChart(histPts, replayIdx, N, replayData.config.alpha);
  renderHistChart(s.histograms[document.getElementById("histMethod").value], document.getElementById("histMethod").value);
}

function renderPChart(pts, idx, maxN, alpha) {
  const svg = document.getElementById("pChart");
  const W = 640, H = 190, L = 42, R = 14, T = 12, B = 24;
  const pw = W - L - R, ph = H - T - B;
  const xMap = h => L + ((h - 1) / Math.max(1, maxN - 1)) * pw;
  const yMap = p => T + (1 - Math.max(0, Math.min(1, p))) * ph;
  let out = "";
  [0, 0.05, 0.25, 0.5, 0.75, 1.0].forEach(y => {
    const yy = yMap(y).toFixed(1);
    const isA = Math.abs(y - alpha) < 1e-6;
    out += `<line x1="${L}" y1="${yy}" x2="${W-R}" y2="${yy}" stroke="${isA ? "#ff4c40" : "#243042"}" stroke-width="${isA ? 1.8 : 1}" ${isA ? 'stroke-dasharray="5 4"' : ""}/>`;
    out += `<text x="${L-5}" y="${parseFloat(yy)+3.5}" fill="${isA ? "#ff8a80" : "#9db0c9"}" font-size="10" text-anchor="end">${y.toFixed(2)}</text>`;
  });
  ["binary", "pw", "filtered", "hybrid"].forEach(m => {
    const linePts = pts.slice(0, idx + 1).map(pt => `${xMap(pt.hand).toFixed(1)},${yMap(pt[m]).toFixed(1)}`).join(" ");
    out += `<polyline fill="none" stroke="${COLORS[m]}" stroke-width="${m === "hybrid" ? 2.8 : 1.9}" points="${linePts}"/>`;
    const last = pts[idx];
    out += `<circle cx="${xMap(last.hand).toFixed(1)}" cy="${yMap(last[m]).toFixed(1)}" r="3.8" fill="${COLORS[m]}"/>`;
  });
  out += `<text x="${W/2}" y="${H-5}" fill="#9db0c9" font-size="10.5" text-anchor="middle">Audited Hands (1 .. ${idx + 1})</text>`;
  svg.innerHTML = out;
}

function renderHistChart(hist, method) {
  const svg = document.getElementById("histChart");
  const W = 540, H = 190, L = 32, R = 14, T = 16, B = 24;
  const pw = W - L - R, ph = H - T - B;
  const maxC = Math.max(1, ...hist.counts);
  const span = Math.max(1e-6, hist.max - hist.min);
  const xMap = v => L + ((v - hist.min) / span) * pw;
  let out = "";
  for (let i = 0; i < hist.counts.length; i++) {
    const x0 = xMap(hist.edges[i]), x1 = xMap(hist.edges[i + 1]);
    const bw = Math.max(1, x1 - x0 - 1.5);
    const bh = (hist.counts[i] / maxC) * ph;
    const tail = hist.edges[i + 1] >= hist.observed;
    const fill = tail ? "rgba(255,76,64,0.8)" : (method === "hybrid" ? "rgba(56,211,153,0.5)" : "rgba(0,157,255,0.5)");
    out += `<rect x="${x0.toFixed(1)}" y="${(T+ph-bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" fill="${fill}" rx="1.5"/>`;
  }
  const ox = xMap(hist.observed).toFixed(1);
  out += `<line x1="${ox}" y1="${T}" x2="${ox}" y2="${T+ph}" stroke="#ffaa00" stroke-width="2.5" stroke-dasharray="5 3"/>`;
  out += `<text x="${Math.min(W-70, Math.max(L+45, parseFloat(ox)))}" y="${T+11}" fill="#ffaa00" font-size="11" font-weight="800" text-anchor="middle">T_real = ${hist.observed.toFixed(2)}</text>`;
  out += `<text x="${W/2}" y="${H-5}" fill="#9db0c9" font-size="10.5" text-anchor="middle">Null Resamples (Red tail = T_b >= T_real)</text>`;
  svg.innerHTML = out;
}

// Event bindings
document.getElementById("modePlayBtn").onclick = () => setMode("play");
document.getElementById("modeLiveBotBtn").onclick = () => setMode("livebot");
document.getElementById("modeReplayBtn").onclick = () => setMode("replay");
document.getElementById("newPlayBtn").onclick = startNewPlaySession;
document.getElementById("hitBtn").onclick = () => playAction("hit");
document.getElementById("standBtn").onclick = () => playAction("stand");
document.getElementById("peekBtn").onclick = togglePeek;
document.getElementById("nextHandBtn").onclick = advanceNextPlayHand;

document.getElementById("randSeedBtn").onclick = () => {
  document.getElementById("liveBotSeed").value = Math.floor(Math.random() * 90000) + 1000;
  startNewLiveBotSession();
};
document.getElementById("newLiveBotBtn").onclick = startNewLiveBotSession;
document.getElementById("botStepBtn").onclick = stepLiveBot;
document.getElementById("botAutoBtn").onclick = toggleLiveBotAuto;

document.getElementById("runReplayBtn").onclick = runReplaySession;
document.getElementById("resetBtn").onclick = () => { stopReplay(); replayIdx = 0; render(); };
document.getElementById("step1Btn").onclick = () => { stopReplay(); if (replayData) { replayIdx = Math.min(replayData.steps.length - 1, replayIdx + 1); render(); } };
document.getElementById("step5Btn").onclick = () => { stopReplay(); if (replayData) { replayIdx = Math.min(replayData.steps.length - 1, replayIdx + 5); render(); } };
document.getElementById("playBtn").onclick = toggleReplay;
document.getElementById("scrubber").oninput = e => { stopReplay(); replayIdx = Math.max(0, parseInt(e.target.value, 10) - 1); render(); };
document.getElementById("histMethod").onchange = render;
document.getElementById("backSelect").onchange = render;
document.getElementById("highContrastToggle").onchange = render;
document.getElementById("toggleEvBtn").onclick = () => {
  document.getElementById("evTablePanel").classList.toggle("hidden");
};

document.addEventListener("keydown", e => {
  if (appMode !== "play" || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  const k = e.key.toLowerCase();
  if (k === "h" && !playState.settled) playAction("hit");
  else if (k === "s" && !playState.settled) playAction("stand");
  else if (k === "p" && !playState.settled) togglePeek();
  else if (k === " " && playState.settled) { e.preventDefault(); advanceNextPlayHand(); }
});

init();
</script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the Balatro live demo UI, sprites, and CRT APIs."""

    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_png(self, path: Path) -> None:
        if not path.exists():
            self._send_json({"error": "Asset not found"}, status=HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/presets":
            self._send_json(PRESETS)
        elif self.path == "/assets/balatro_deck.png":
            self._send_png(ASSETS_DIR / "balatro_deck.png")
        elif self.path == "/assets/balatro_backs.png":
            self._send_png(ASSETS_DIR / "balatro_backs.png")
        else:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))

            if self.path == "/api/session":
                payload = build_demo_session(
                    bot_key=str(req.get("bot_key", "stealth_threshold")),
                    param=float(req.get("param", 0.25)),
                    N=int(req.get("N", 100)),
                    B=int(req.get("B", 499)),
                    seed=int(req.get("seed", 6)),
                )
                self._send_json(payload)
            elif self.path == "/api/play/new":
                sess = PlaySession(
                    seed=int(req.get("seed", 42)),
                    B=int(req.get("B", 499)),
                )
                PLAY_SESSIONS[sess.session_id] = sess
                first_hand = sess.deal_next() if sess.current_dealt is None else None
                # deal_next() was already called in __init__, return clean initial payload
                pub = sess.current_dealt.public_state
                total, is_soft = evaluate_hand(pub.player_cards)
                q_hole = sess.current_table[sess.current_dealt.dealer_hole]
                best_hole_action = "hit" if q_hole["hit"] > q_hole["stand"] else "stand"
                hand_payload = {
                    "hand_num": 1,
                    "player": sess.current_sprites["player"],
                    "dealer_up": sess.current_sprites["dealer_up"],
                    "dealer_hole": sess.current_sprites["dealer_hole"],
                    "total": int(total),
                    "is_soft": bool(is_soft),
                    "prefix_count": int(sum(pub.prefix_counts)),
                    "hilo_tc": round(float(compute_hilo_true_count(pub)), 2),
                    "retained": bool(keep_hand(sess.current_table, TIE_TOLERANCE)),
                    "basic_action": sess.basic.choose_action(pub),
                    "best_hole_action": best_hole_action,
                    "hole_ev_hit": round(float(q_hole["hit"]), 4),
                    "hole_ev_stand": round(float(q_hole["stand"]), 4),
                    "ranks": _rank_rows_payload(
                        sess.current_table, sess.current_probs, sess.current_dealt.dealer_hole
                    ),
                }
                self._send_json({"session_id": sess.session_id, "hand": hand_payload})
            elif self.path == "/api/play/act":
                sid = str(req.get("session_id", ""))
                sess = PLAY_SESSIONS.get(sid)
                if sess is None:
                    self._send_json({"error": "Unknown session_id"}, status=HTTPStatus.NOT_FOUND)
                    return
                payload = sess.act(
                    action=str(req.get("action", "stand")),
                    peeked=bool(req.get("peeked", False)),
                )
                self._send_json(payload)
            elif self.path == "/api/play/bot_step":
                sid = str(req.get("session_id", ""))
                sess = PLAY_SESSIONS.get(sid)
                if sess is None:
                    self._send_json({"error": "Unknown session_id"}, status=HTTPStatus.NOT_FOUND)
                    return
                payload = sess.bot_step(
                    bot_key=str(req.get("bot_key", "stealth_threshold")),
                    param=float(req.get("param", 0.25)),
                )
                self._send_json(payload)
            else:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Balatro Blackjack CRT Demo running at {url} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down live demo server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
