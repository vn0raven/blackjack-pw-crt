"""Simplified 100% live Balatro-themed Blackjack + CRT Auditor demo (no premade replays)."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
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


def _rank_label(rank: int) -> str:
    return "A" if rank == 11 else str(rank)


def _card_sprite(rank: int, rng: np.random.Generator) -> dict:
    """Map numeric simulator rank (2..11) to a cosmetic Balatro deck sprite coordinate."""
    if rank == 11:
        col = 0
    elif rank == 10:
        col = int(rng.choice([9, 10, 11, 12]))
    else:
        col = rank - 1
    suit = int(rng.integers(0, 4))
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
    """Compute exact CRT p-values, Z-scores, and null histograms on records."""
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
    exceedances: dict[str, int] = {}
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
        exceedances[name] = exc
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
        exceedances["hybrid"] = B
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
        exceedances["hybrid"] = exc_h
        p_vals["hybrid"] = round((1 + exc_h) / float(B + 1), 4)

    obs_idx = int(observed[-1])
    return {
        "p_values": p_vals,
        "exceedances": exceedances,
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
    """Ephemeral, 100% live Blackjack + CRT audit session."""

    def __init__(self, seed: int | None = None, B: int = 499, alpha: float = 0.05) -> None:
        self.session_id = uuid.uuid4().hex[:12]
        self.seed = secrets.randbits(31) if seed is None else int(seed)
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
        self.current_hand_payload: dict = self.deal_next()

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

        payload = {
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
        self.current_hand_payload = payload
        return payload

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
            "seed": self.seed,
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
        res["settled"]["bot_key"] = bot_key
        res["settled"]["hole_accessed"] = bool(rec.hole_accessed)
        res["settled"]["sprites"] = prev_sprites
        res["settled"]["ranks"] = _rank_rows_payload(prev_table, prev_probs, prev_dealt.dealer_hole)
        res["settled"]["prefix_count"] = int(sum(pub.prefix_counts))
        res["settled"]["hilo_tc"] = round(float(compute_hilo_true_count(pub)), 2)
        res["settled"]["retained"] = bool(keep_hand(prev_table, TIE_TOLERANCE))
        return res


# Ephemeral single-session store: cleared on every /api/live/new so nothing is retained.
LIVE_SESSIONS: dict[str, PlaySession] = {}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Balatro Live CRT Auditor</title>
<style>
  :root {
    --felt-1: #234d3e;
    --felt-2: #112720;
    --panel: #1d2531;
    --panel-2: #273040;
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
  html, body { margin: 0; height: 100%; }
  body {
    color: var(--text);
    font-family: "Trebuchet MS", "Segoe UI", system-ui, sans-serif;
    background: radial-gradient(circle at 60% 35%, var(--felt-1) 0%, var(--felt-2) 72%, #0a1411 100%);
    height: 100vh;
    overflow: hidden;
  }
  body::after {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background: repeating-linear-gradient(
      to bottom,
      rgba(255,255,255,0.022) 0px,
      rgba(255,255,255,0.022) 1px,
      transparent 1px,
      transparent 3px
    );
    z-index: 999;
  }
  .layout {
    max-width: 1560px;
    height: 100vh;
    margin: 0 auto;
    padding: 10px 14px;
    display: grid;
    grid-template-columns: 296px 1fr;
    gap: 12px;
  }
  .b-panel {
    background: var(--panel);
    border: 2.5px solid var(--border);
    border-radius: 11px;
    box-shadow: 0 4px 0 #0d1219, 0 8px 18px rgba(0,0,0,0.4);
    padding: 9px 11px;
  }
  .b-sub {
    background: var(--panel-2);
    border: 2px solid #39465b;
    border-radius: 8px;
    padding: 6px 8px;
  }

  /* LEFT SIDEBAR */
  .sidebar {
    display: flex;
    flex-direction: column;
    gap: 8px;
    height: 100%;
    min-height: 0;
  }
  .blind-banner {
    text-align: center;
    padding: 8px 8px 9px;
    border-radius: 10px;
    border: 3px solid var(--gold);
    box-shadow: 0 4px 0 #140d04;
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
    from { box-shadow: 0 4px 0 #1f0505, 0 0 8px rgba(255,76,64,0.4); }
    to { box-shadow: 0 4px 0 #1f0505, 0 0 20px rgba(255,76,64,0.9); }
  }
  .blind-title { font-size: 10.5px; letter-spacing: 1.3px; text-transform: uppercase; color: var(--gold); font-weight: 800; }
  .blind-state { font-size: 18px; font-weight: 900; margin-top: 2px; text-shadow: 0 2px 0 #000; }
  .blind-sub { font-size: 11px; color: #dbeafe; margin-top: 2px; }

  .chips-mult {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 6px;
    align-items: center;
    text-align: center;
  }
  .chip-box {
    background: var(--blue); border-radius: 7px; padding: 5px 4px;
    box-shadow: 0 3px 0 #005b99; font-weight: 900;
  }
  .mult-box {
    background: var(--red); border-radius: 7px; padding: 5px 4px;
    box-shadow: 0 3px 0 #991f17; font-weight: 900;
  }
  .chip-box.active-driver, .mult-box.active-driver { outline: 2.5px solid var(--gold); }
  .box-lbl { font-size: 9.5px; text-transform: uppercase; opacity: 0.92; }
  .box-num { font-size: 17px; font-variant-numeric: tabular-nums; }
  .hyb-total {
    margin-top: 6px; background: #141923; border: 2px solid var(--gold);
    border-radius: 7px; padding: 4px 9px;
    display: flex; justify-content: space-between; align-items: center; font-weight: 900;
  }

  .method-list { display: flex; flex-direction: column; gap: 5px; }
  .m-row {
    display: flex; justify-content: space-between; align-items: center;
    background: var(--panel-2); border: 1.5px solid #354257; border-radius: 7px;
    padding: 5px 8px; font-size: 12px;
  }
  .m-left { display: flex; align-items: center; gap: 6px; font-weight: 800; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  .m-p { font-size: 14px; font-weight: 900; font-variant-numeric: tabular-nums; }

  .pill {
    display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 10.5px; font-weight: 800;
  }
  .p-red { background: var(--red); color: #fff; }
  .p-green { background: #147a57; color: #fff; }
  .p-gold { background: var(--gold); color: #1b1200; }
  .p-stone { background: #64748b; color: #f1f5f9; }
  .p-live {
    background: rgba(16,185,129,0.18); color: #34d399; border: 1.5px solid #34d399;
    font-size: 10.5px; padding: 2px 8px; border-radius: 999px; font-weight: 800;
    white-space: nowrap; text-align: center;
  }

  .bank-row { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; text-align: center; }
  .bank-val { font-size: 19px; font-weight: 900; color: var(--gold); }

  /* RIGHT ARENA: LOCKED 100vh FLEX COLUMN */
  .arena {
    display: flex;
    flex-direction: column;
    gap: 8px;
    height: 100%;
    min-height: 0;
  }

  /* LOCKED 3-ZONE TOP COMMAND DECK */
  .topbar {
    flex: 0 0 74px;
    display: grid;
    grid-template-columns: 235px 1fr 196px;
    align-items: center;
    gap: 10px;
    padding: 7px 11px;
    position: relative;
  }
  .zone-left {
    display: grid;
    grid-template-rows: 1fr auto;
    gap: 5px;
  }
  .seg-pair {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }
  .zone-center {
    height: 58px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #161d27;
    border: 1.5px solid #313d52;
    border-radius: 8px;
    padding: 4px 10px;
  }
  .bot-deck {
    width: 100%;
    display: grid;
    grid-template-columns: 1fr 170px;
    align-items: center;
    gap: 10px;
  }
  .bot-pills {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 4px;
  }
  .knob-deck {
    display: grid;
    grid-template-columns: 26px 46px 26px 1fr;
    align-items: center;
    gap: 4px;
    background: var(--panel-2);
    border: 1.5px solid #39465b;
    border-radius: 8px;
    padding: 3px 6px;
    transition: opacity 0.15s ease;
  }
  .knob-deck.locked { opacity: 0.42; pointer-events: none; }
  .knob-btn {
    padding: 2px 0;
    font-size: 13px;
    line-height: 1;
    text-align: center;
  }
  .knob-svg {
    width: 42px; height: 42px; cursor: pointer; display: block; margin: 0 auto;
    background: transparent !important; border: none !important;
  }
  .knob-readout { text-align: left; }
  .knob-lbl { font-size: 9px; color: var(--muted); font-weight: 800; text-transform: uppercase; }
  .knob-val { font-size: 13px; font-weight: 900; color: var(--gold); font-variant-numeric: tabular-nums; }

  .zone-right {
    display: grid;
    grid-template-rows: 1fr 1fr;
    gap: 5px;
  }
  .zone-right-bot {
    display: grid;
    grid-template-columns: 1fr 38px;
    gap: 5px;
  }

  button {
    font-family: inherit;
    background: var(--panel-2); color: var(--text);
    border: 2px solid var(--border); border-radius: 7px;
    padding: 4px 9px; font-size: 11.5px; font-weight: 800;
    cursor: pointer; box-shadow: 0 3px 0 #10151f; transition: transform 0.08s ease;
    white-space: nowrap;
  }
  button:active { transform: translateY(2px); box-shadow: 0 1px 0 #10151f; }
  button.tab-active { background: var(--gold); color: #1f1400; border-color: #ffe082; box-shadow: 0 3px 0 #996600; }
  button.chip-active { background: var(--blue); border-color: #7cd0ff; box-shadow: 0 3px 0 #005b99; }
  button.btn-hit { background: var(--blue); border-color: #7cd0ff; box-shadow: 0 4px 0 #005b99; font-size: 13.5px; padding: 7px 16px; }
  button.btn-stand { background: var(--red); border-color: #ff9c96; box-shadow: 0 4px 0 #991f17; font-size: 13.5px; padding: 7px 16px; }
  button.btn-peek { background: var(--purple); border-color: #dcc2ff; box-shadow: 0 4px 0 #5b2c99; font-size: 12.5px; padding: 7px 12px; }
  button.btn-next { background: var(--gold); color: #1b1200; border-color: #ffe082; box-shadow: 0 4px 0 #996600; font-size: 13.5px; padding: 7px 16px; }

  .seg-group {
    display: inline-flex;
    background: #141a24;
    border: 1.5px solid #354257;
    border-radius: 7px;
    padding: 2px;
    gap: 2px;
  }
  .seg-group button {
    border: none;
    box-shadow: none;
    background: transparent;
    padding: 3px 8px;
    font-size: 11px;
    border-radius: 5px;
    color: var(--muted);
  }
  .seg-group button.seg-on {
    background: var(--gold);
    color: #1b1200;
    box-shadow: 0 2px 0 #996600;
  }
  .seg-group button.seg-blue {
    background: var(--blue);
    color: #fff;
    box-shadow: 0 2px 0 #005b99;
  }

  /* FELT TABLE */
  .felt-table {
    flex: 1 1 auto;
    min-height: 0;
    border-radius: 14px;
    border: 3px solid #3c6e5c;
    background: radial-gradient(ellipse at center, #255c4a 0%, #163b2f 75%, #0e2820 100%);
    box-shadow: inset 0 0 36px rgba(0,0,0,0.55), 0 6px 0 #0a1813;
    padding: 10px 16px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 6px;
  }
  .table-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    min-height: 118px;
  }
  .cards-zone { display: flex; flex-direction: column; gap: 4px; }
  .zone-hdr {
    display: flex; align-items: center; gap: 8px;
    font-size: 12px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.7px; color: #cbd5e1;
  }
  .card-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; min-height: 113px; }

  .b-card-wrap { width: 84px; height: 113px; perspective: 600px; transition: transform 0.14s ease; }
  .b-card-wrap:hover { transform: translateY(-4px) rotate(-1.5deg); }
  .b-card-inner {
    width: 100%; height: 100%; position: relative;
    transform-style: preserve-3d; transition: transform 0.36s cubic-bezier(.2,.8,.2,1);
  }
  .b-card-inner.flipped { transform: rotateY(180deg); }
  .b-face, .b-back {
    position: absolute; inset: 0; backface-visibility: hidden; border-radius: 7px;
    box-shadow: 0 5px 0 rgba(0,0,0,0.45), 0 7px 12px rgba(0,0,0,0.38);
    image-rendering: pixelated; background-repeat: no-repeat;
  }
  .b-face { background-image: url('/assets/balatro_deck.png'); background-size: 1177px 1006px; }
  .b-back { background-image: url('/assets/balatro_backs.png'); background-size: 588px 565px; transform: rotateY(180deg); }
  .b-card-wrap.peeked .b-back, .b-card-wrap.peeked .b-face { outline: 3px solid var(--purple); }

  .mid-strip {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
    background: rgba(11, 20, 17, 0.72);
    border: 1.5px solid #2e5346;
    border-radius: 8px;
    padding: 5px 12px;
  }
  .action-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    min-height: 38px;
  }
  .result-banner { font-size: 16px; font-weight: 900; padding: 5px 12px; border-radius: 8px; }
  .res-win { background: #147a57; border: 2px solid var(--green); }
  .res-loss { background: #7f1d1d; border: 2px solid var(--red); }
  .res-push { background: #475569; border: 2px solid #cbd5e1; }
  .peek-hint {
    background: rgba(91, 44, 153, 0.42); border: 2px solid var(--purple);
    border-radius: 8px; padding: 4px 10px; font-size: 12px; font-weight: 800;
  }

  /* BOTTOM ANALYTICS DOCK (LOCKED ABOVE FOLD, CRISP SVG RATIO) */
  .charts-dock {
    flex: 0 0 186px;
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 10px;
    min-height: 0;
  }
  .chart-card { display: flex; flex-direction: column; min-height: 0; padding: 7px 10px; }
  .chart-hdr {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11px; font-weight: 900; text-transform: uppercase; color: var(--muted);
    margin-bottom: 4px;
  }
  .chart-svg {
    width: 100%; height: 146px; display: block;
    background: #101722; border: 1.5px solid #2c384b; border-radius: 7px;
  }

  /* POPOVERS & MODAL */
  .popover {
    position: absolute; right: 10px; top: 76px; z-index: 50;
    width: 258px; display: flex; flex-direction: column; gap: 9px;
  }
  .swatch-row { display: flex; gap: 6px; }
  .swatch {
    width: 28px; height: 22px; border-radius: 5px; padding: 0;
    border: 2px solid #64748b; box-shadow: none;
  }
  .swatch.active { border-color: var(--gold); outline: 2px solid var(--gold); }
  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(7,12,16,0.75); z-index: 100;
    display: flex; align-items: center; justify-content: center;
  }
  .modal-box { width: min(680px, 92vw); max-height: 85vh; overflow: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }
  th, td { padding: 5px 7px; text-align: right; border-bottom: 1px solid #2d3849; }
  th:first-child, td:first-child { text-align: left; }
  tr.actual-row { background: rgba(56,211,153,0.18); font-weight: 800; }
  tr.illegal-row { opacity: 0.4; }
  .hidden { display: none !important; }
  @media (max-width: 1050px) {
    body { height: auto; overflow: auto; }
    .layout { height: auto; grid-template-columns: 1fr; }
    .topbar { grid-template-columns: 1fr; height: auto; }
    .charts-dock { flex: none; grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="layout">
  <!-- LEFT BALATRO CRT HUD -->
  <div class="sidebar">
    <div class="blind-banner clear" id="blindBanner">
      <div class="blind-title">CRT AUDIT BLIND</div>
      <div class="blind-state" id="blindState">SESSION CLEAR</div>
      <div class="blind-sub" id="blindSub">Awaiting Hand #1</div>
    </div>

    <div class="b-panel">
      <div style="font-size:10.5px; color:var(--muted); font-weight:800; text-transform:uppercase; margin-bottom:5px;">
        Exact Hybrid Omnibus (No ML)
      </div>
      <div class="chips-mult">
        <div class="chip-box" id="zBinBox">
          <div class="box-lbl">Z_binary</div>
          <div class="box-num" id="zBinVal">0.00</div>
        </div>
        <div style="font-weight:900; color:var(--gold); font-size:13px;">max</div>
        <div class="mult-box" id="zFiltBox">
          <div class="box-lbl">Z_filtered</div>
          <div class="box-num" id="zFiltVal">0.00</div>
        </div>
      </div>
      <div class="hyb-total">
        <span style="font-size:11.5px; color:var(--gold);">T_hybrid</span>
        <span id="zHybVal" style="font-size:18px; color:var(--gold);">0.000</span>
      </div>
    </div>

    <div class="b-panel" style="flex:1 1 auto; display:flex; flex-direction:column; justify-content:space-between;">
      <div>
        <div style="font-size:10.5px; color:var(--muted); font-weight:800; text-transform:uppercase; margin-bottom:5px;">
          Live CRT Scorers (alpha = 0.05)
        </div>
        <div class="method-list" id="methodList"></div>
      </div>
      <div style="margin-top:8px;">
        <div class="bank-row">
          <div class="b-sub">
            <div style="font-size:9.5px; color:var(--muted); font-weight:800;">BANKROLL</div>
            <div class="bank-val" id="bankrollVal">$0</div>
          </div>
          <div class="b-sub">
            <div style="font-size:9.5px; color:var(--muted); font-weight:800;">W / L / P</div>
            <div style="font-size:15px; font-weight:900; margin-top:3px;" id="wlpVal">0 / 0 / 0</div>
          </div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:10.5px; color:var(--muted); margin-top:6px;">
          <span id="retainStat">Retained: 0/0 (0%)</span>
          <span id="devStat">Changed: 0 (0%)</span>
        </div>
      </div>
    </div>
  </div>

  <!-- RIGHT MAIN ARENA -->
  <div class="arena">
    <!-- LOCKED 3-ZONE TOP COMMAND DECK -->
    <div class="b-panel topbar">
      <div class="zone-left">
        <div class="seg-pair">
          <button id="modePlayBtn" class="tab-active">YOU PLAY</button>
          <button id="modeBotBtn">LIVE BOT</button>
        </div>
        <span class="p-live" id="liveSeedBadge">● LIVE · FRESH SEED</span>
      </div>

      <div class="zone-center">
        <div id="humanPlate" style="font-size:12px; font-weight:800; color:#cbd5e1; letter-spacing:0.4px;">
          HUMAN TABLE — <span style="color:var(--blue)">H</span> HIT · <span style="color:var(--red)">S</span> STAND · <span style="color:var(--purple)">P</span> PEEK HOLE · <span style="color:var(--gold)">SPACE</span> NEXT
        </div>

        <div id="botDeck" class="bot-deck hidden">
          <div class="bot-pills">
            <button class="bot-pill" data-bot="basic_strategy" data-honest="1">Basic</button>
            <button class="bot-pill" data-bot="hilo_counter" data-honest="1">Hi-Lo</button>
            <button class="bot-pill" data-bot="exact_composition" data-honest="1">Exact</button>
            <button class="bot-pill" data-bot="uniform" data-honest="0">Uniform</button>
            <button class="bot-pill" data-bot="high_impact" data-honest="0">Targeted</button>
            <button class="bot-pill chip-active" data-bot="stealth_threshold" data-honest="0">Stealth</button>
          </div>

          <div class="knob-deck" id="knobDeck">
            <button class="knob-btn" id="knobMinus" title="Decrease">−</button>
            <svg class="knob-svg" id="knobSvg" viewBox="0 0 44 44" title="Click to cycle Rate / Delta">
              <circle cx="22" cy="22" r="18" fill="#141a24" stroke="#435066" stroke-width="2.5"/>
              <path d="M 9 31 A 16 16 0 1 1 35 31" fill="none" stroke="#334155" stroke-width="2.5" stroke-linecap="round"/>
              <line id="knobNeedle" x1="22" y1="22" x2="22" y2="8" stroke="#ffaa00" stroke-width="3" stroke-linecap="round"/>
              <circle cx="22" cy="22" r="4" fill="#ffaa00"/>
            </svg>
            <button class="knob-btn" id="knobPlus" title="Increase">+</button>
            <div class="knob-readout">
              <div class="knob-lbl" id="knobLbl">Delta δ</div>
              <div class="knob-val" id="knobVal">0.25</div>
            </div>
          </div>
        </div>
      </div>

      <div class="zone-right">
        <button id="newRunBtn" class="tab-active">New Live Run</button>
        <div class="zone-right-bot">
          <button id="openEvBtn">EV Table</button>
          <button id="settingsBtn" title="Settings">⚙</button>
        </div>
      </div>

      <!-- ZERO-DROPDOWN SETTINGS POPOVER -->
      <div id="settingsPopover" class="b-panel popover hidden">
        <div>
          <div style="font-size:10.5px; font-weight:800; color:var(--muted); margin-bottom:4px;">CARD BACK</div>
          <div class="swatch-row">
            <button class="swatch active" data-back="red" style="background:#e11d48;" title="Red"></button>
            <button class="swatch" data-back="blue" style="background:#0284c7;" title="Blue"></button>
            <button class="swatch" data-back="gold" style="background:#d97706;" title="Gold"></button>
            <button class="swatch" data-back="green" style="background:#059669;" title="Green"></button>
            <button class="swatch" data-back="black" style="background:#334155;" title="Black"></button>
          </div>
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span style="font-size:11px; font-weight:800; color:var(--muted);">RESAMPLES (B)</span>
          <div class="seg-group" id="bSegGroup">
            <button data-b="199">199</button>
            <button data-b="499" class="seg-on">499</button>
            <button data-b="999">999</button>
          </div>
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span style="font-size:11px; font-weight:800; color:var(--muted);">HIGH-CONTRAST</span>
          <button id="hcToggleBtn" class="chip-active" style="padding:3px 10px;">ON</button>
        </div>
      </div>
    </div>

    <!-- BALATRO FELT TABLE -->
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
          <div style="font-size:11px; color:var(--muted); font-weight:800;">HAND</div>
          <div style="font-size:24px; font-weight:900; color:var(--gold);" id="bigHandNum">#1</div>
          <div id="filterPill" class="pill p-gold" style="margin-top:3px;">RETAINED</div>
        </div>
      </div>

      <div class="mid-strip">
        <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
          <span class="pill p-stone" id="prefixPill">Discards: 0</span>
          <span class="pill p-green" id="hiloPill">Hi-Lo TC: 0.0</span>
          <span class="pill p-gold" id="basicPill">Basic: HIT</span>
        </div>
        <div id="handScoreStrip" style="font-size:11.5px; font-weight:800; color:#cbd5e1;">
          Awaiting decision...
        </div>
      </div>

      <div class="table-row">
        <div class="cards-zone">
          <div class="zone-hdr">
            <span>Player Hand</span>
            <span class="pill p-gold" id="playerTotalPill">Total: --</span>
          </div>
          <div class="card-row" id="playerCardsRow"></div>
        </div>
        <div style="display:flex; flex-direction:column; align-items:flex-end; gap:6px;">
          <div id="resultBanner" class="result-banner hidden">WIN +$1</div>
          <div id="peekHintBox" class="peek-hint hidden"></div>
        </div>
      </div>

      <div class="action-bar" id="humanActionBar">
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <button id="hitBtn" class="btn-hit">HIT (H)</button>
          <button id="standBtn" class="btn-stand">STAND (S)</button>
          <button id="peekBtn" class="btn-peek">PEEK HOLE (P)</button>
          <button id="nextHandBtn" class="btn-next hidden">NEXT HAND (Space)</button>
        </div>
        <span style="font-size:11.5px; color:#cbd5e1; font-weight:700;">
          Play honestly, count cards, or press P to peek &amp; cheat live!
        </span>
      </div>

      <div class="action-bar hidden" id="botActionBar">
        <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
          <button id="botStepBtn" class="btn-hit">STEP</button>
          <div class="seg-group" id="stepSizeGroup" title="Hands per STEP click">
            <button data-step="1" class="seg-blue">+1</button>
            <button data-step="5">+5</button>
            <button data-step="10">+10</button>
          </div>
          <button id="botAutoBtn" class="btn-next">AUTO-PLAY</button>
          <div class="seg-group" id="speedGroup" title="Auto-Play Speed">
            <button data-ms="650">1×</button>
            <button data-ms="240" class="seg-on">2×</button>
            <button data-ms="80">4×</button>
            <button data-ms="10">MAX</button>
          </div>
        </div>
        <div style="display:flex; gap:7px; align-items:center;">
          <span style="font-size:10.5px; font-weight:800; color:var(--muted);">TARGET N</span>
          <div class="seg-group" id="targetNGroup" title="Stop Auto-Play at N hands">
            <button data-n="25">25</button>
            <button data-n="50">50</button>
            <button data-n="100" class="seg-on">100</button>
            <button data-n="200">200</button>
            <button data-n="0">∞</button>
          </div>
          <span id="targetDonePill" class="pill p-gold hidden">TARGET REACHED</span>
        </div>
      </div>
    </div>

    <!-- BOTTOM ANALYTICS DOCK -->
    <div class="charts-dock">
      <div class="b-panel chart-card">
        <div class="chart-hdr">
          <span>Live Running p-Value Trajectory (Red dashed = 0.05)</span>
          <span id="flagSummaryNote" style="color:var(--gold); font-size:10.5px;"></span>
        </div>
        <svg class="chart-svg" id="pChart" viewBox="0 0 640 146"></svg>
      </div>
      <div class="b-panel chart-card">
        <div class="chart-hdr">
          <span id="histTailReadout">Tail: 0 / 499</span>
          <div class="seg-group" id="histSegGroup">
            <button data-m="hybrid" class="seg-on">Hybrid</button>
            <button data-m="binary">Binary</button>
            <button data-m="filtered">Filtered</button>
          </div>
        </div>
        <svg class="chart-svg" id="histChart" viewBox="0 0 540 146"></svg>
      </div>
    </div>
  </div>
</div>

<!-- EV TABLE MODAL -->
<div id="evModal" class="modal-backdrop hidden">
  <div class="b-panel modal-box">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <span style="font-size:13px; font-weight:900; color:var(--gold); text-transform:uppercase;">
        Peek-Conditioned P(H | X) &amp; Exact Conditional EV Table
      </span>
      <button id="closeEvBtn" style="padding:4px 10px;">Close</button>
    </div>
    <table>
      <thead>
        <tr><th>Hole h</th><th>P(H=h | X)</th><th>Q(hit)</th><th>Q(stand)</th><th>Margin (hit-stand)</th></tr>
      </thead>
      <tbody id="rankTableBody"></tbody>
    </table>
  </div>
</div>

<script>
const COLORS = { binary: "#009dff", pw: "#ffaa00", filtered: "#b47bff", hybrid: "#38d399" };
const LABELS = { binary: "Binary CRT", pw: "Original PW", filtered: "Filtered PW", hybrid: "Exact Hybrid" };
const BACK_COORDS = { red: [0, 0], blue: [0, 2], gold: [1, 2], green: [2, 2], black: [3, 2] };
const KNOB_VALUES = [0.10, 0.15, 0.25, 0.35, 0.50, 1.00];

let mode = "play"; // "play" | "bot"
let cfg = {
  botKey: "stealth_threshold",
  isHonest: false,
  knobIdx: 2, // 0.25
  stepSize: 1,
  speedMs: 240,
  targetN: 100,
  B: 499,
  back: "red",
  highContrast: true,
  histMethod: "hybrid"
};

let state = {
  sessionId: null,
  seed: null,
  currentHand: null,
  settled: null,
  audit: null,
  peeked: false,
  nextHandBuffer: null,
  autoRunning: false,
  inFlight: false
};

function updateKnobUI() {
  const deck = document.getElementById("knobDeck");
  const lbl = document.getElementById("knobLbl");
  const valEl = document.getElementById("knobVal");
  const needle = document.getElementById("knobNeedle");
  const val = KNOB_VALUES[cfg.knobIdx];

  if (cfg.isHonest) {
    deck.classList.add("locked");
    lbl.textContent = "Honest";
    valEl.textContent = "LOCKED";
    needle.setAttribute("x2", "22");
    needle.setAttribute("y2", "22");
    return;
  }
  deck.classList.remove("locked");
  lbl.textContent = cfg.botKey === "stealth_threshold" ? "Delta δ" : "Leak Rate";
  valEl.textContent = cfg.botKey === "stealth_threshold" ? val.toFixed(2) : `${Math.round(val * 100)}%`;

  // Angle from -135 deg to +135 deg
  const frac = cfg.knobIdx / (KNOB_VALUES.length - 1);
  const rad = ((-135 + frac * 270) - 90) * Math.PI / 180;
  needle.setAttribute("x2", (22 + 13 * Math.cos(rad)).toFixed(1));
  needle.setAttribute("y2", (22 + 13 * Math.sin(rad)).toFixed(1));
}

function cardSpriteHTML(card, faceDown = false, peeked = false) {
  const [bc, br] = BACK_COORDS[cfg.back] || [0, 0];
  const fx = -(5 + card.col * 74) * 1.217;
  const fy = -((cfg.highContrast ? 435 : 24) + card.suit * 98) * 1.217;
  const bx = -(bc * 71) * 1.183;
  const by = -(br * 95) * 1.190;
  return `<div class="b-card-wrap ${peeked ? "peeked" : ""}">
    <div class="b-card-inner ${faceDown ? "flipped" : ""}">
      <div class="b-face" style="background-position:${fx.toFixed(1)}px ${fy.toFixed(1)}px;"></div>
      <div class="b-back" style="background-position:${bx.toFixed(1)}px ${by.toFixed(1)}px;"></div>
    </div>
  </div>`;
}

async function startFreshLiveSession() {
  stopAuto();
  document.getElementById("targetDonePill").classList.add("hidden");
  const res = await fetch("/api/live/new", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({B: cfg.B})
  });
  const data = await res.json();
  state = {
    sessionId: data.session_id,
    seed: data.seed,
    currentHand: data.hand,
    settled: null,
    audit: null,
    peeked: false,
    nextHandBuffer: null,
    autoRunning: false,
    inFlight: false
  };
  document.getElementById("liveSeedBadge").textContent = `● LIVE · FRESH SEED #${data.seed}`;
  render();
}

function setMode(nextMode) {
  mode = nextMode;
  document.getElementById("modePlayBtn").classList.toggle("tab-active", mode === "play");
  document.getElementById("modeBotBtn").classList.toggle("tab-active", mode === "bot");
  document.getElementById("humanPlate").classList.toggle("hidden", mode !== "play");
  document.getElementById("botDeck").classList.toggle("hidden", mode !== "bot");
  document.getElementById("humanActionBar").classList.toggle("hidden", mode !== "play");
  document.getElementById("botActionBar").classList.toggle("hidden", mode !== "bot");
  updateKnobUI();
  startFreshLiveSession();
}

async function playHuman(action) {
  if (!state.sessionId || state.settled || state.inFlight) return;
  state.inFlight = true;
  try {
    const res = await fetch("/api/live/act", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({session_id: state.sessionId, action, peeked: state.peeked})
    });
    const data = await res.json();
    state.settled = data.settled;
    state.audit = data.audit;
    state.nextHandBuffer = data.next_hand;
    render();
  } finally {
    state.inFlight = false;
  }
}

function advanceHumanHand() {
  if (!state.nextHandBuffer) return;
  state.currentHand = state.nextHandBuffer;
  state.nextHandBuffer = null;
  state.settled = null;
  state.peeked = false;
  render();
}

async function stepLiveBotOnce() {
  if (!state.sessionId) return;
  const param = KNOB_VALUES[cfg.knobIdx];
  const res = await fetch("/api/live/bot_step", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({session_id: state.sessionId, bot_key: cfg.botKey, param})
  });
  const data = await res.json();
  state.settled = data.settled;
  state.audit = data.audit;
  state.currentHand = data.next_hand;
}

async function stepLiveBotBatch(count) {
  if (!state.sessionId || state.inFlight) return;
  state.inFlight = true;
  try {
    for (let i = 0; i < count; i++) {
      await stepLiveBotOnce();
      if (cfg.targetN > 0 && state.audit && state.audit.p_history.length >= cfg.targetN) {
        document.getElementById("targetDonePill").classList.remove("hidden");
        break;
      }
    }
    render();
  } finally {
    state.inFlight = false;
  }
}

function stopAuto() {
  state.autoRunning = false;
  document.getElementById("botAutoBtn").textContent = "AUTO-PLAY";
}

async function toggleAuto() {
  if (state.autoRunning) { stopAuto(); return; }
  if (cfg.targetN > 0 && state.audit && state.audit.p_history.length >= cfg.targetN) {
    await startFreshLiveSession();
  }
  state.autoRunning = true;
  document.getElementById("botAutoBtn").textContent = "PAUSE";
  while (state.autoRunning && mode === "bot") {
    if (!state.inFlight) {
      state.inFlight = true;
      try {
        await stepLiveBotOnce();
        render();
      } finally {
        state.inFlight = false;
      }
    }
    if (cfg.targetN > 0 && state.audit && state.audit.p_history.length >= cfg.targetN) {
      document.getElementById("targetDonePill").classList.remove("hidden");
      stopAuto();
      break;
    }
    await new Promise(r => setTimeout(r, cfg.speedMs));
  }
}

function renderSidebar(audit) {
  const banner = document.getElementById("blindBanner");
  const stateEl = document.getElementById("blindState");
  const subEl = document.getElementById("blindSub");

  if (!audit) {
    banner.className = "blind-banner clear";
    stateEl.textContent = "SESSION CLEAR";
    subEl.textContent = "100% live — no precomputed data";
    document.getElementById("zBinVal").textContent = "0.00";
    document.getElementById("zFiltVal").textContent = "0.00";
    document.getElementById("zHybVal").textContent = "0.000";
    document.getElementById("zBinBox").classList.remove("active-driver");
    document.getElementById("zFiltBox").classList.remove("active-driver");
    document.getElementById("methodList").innerHTML = ["binary", "pw", "filtered", "hybrid"].map(m =>
      `<div class="m-row"><span class="m-left"><span class="dot" style="background:${COLORS[m]}"></span>${LABELS[m]}</span><span class="m-p">1.0000</span></div>`
    ).join("");
    document.getElementById("bankrollVal").textContent = "$0";
    document.getElementById("wlpVal").textContent = "0 / 0 / 0";
    document.getElementById("retainStat").textContent = "Retained: 0/0 (0%)";
    document.getElementById("devStat").textContent = "Changed: 0 (0%)";
    return;
  }

  const flagged = audit.p_values.hybrid <= audit.alpha;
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

  const n = audit.p_history.length;
  document.getElementById("methodList").innerHTML = ["binary", "pw", "filtered", "hybrid"].map(m => {
    const pv = audit.p_values[m];
    const isF = pv <= audit.alpha;
    const fhM = audit.first_flag_hand[m];
    return `<div class="m-row">
      <div>
        <div class="m-left"><span class="dot" style="background:${COLORS[m]}"></span>${LABELS[m]}</div>
        <div style="font-size:10px; color:var(--muted);">1st flag: ${fhM ? "#" + fhM : "--"}</div>
      </div>
      <div style="text-align:right;">
        <div class="m-p">${pv.toFixed(4)}</div>
        <span class="pill ${isF ? "p-red" : "p-green"}">${isF ? "FLAG" : "CLEAR"}</span>
      </div>
    </div>`;
  }).join("");

  const retPct = n > 0 ? Math.round((audit.retained_so_far / n) * 100) : 0;
  const devPct = n > 0 ? ((audit.deviations / n) * 100).toFixed(1) : "0.0";
  document.getElementById("bankrollVal").textContent = (audit.bankroll >= 0 ? "$" : "-$") + Math.abs(audit.bankroll);
  document.getElementById("wlpVal").textContent = `${audit.wlp.w} / ${audit.wlp.l} / ${audit.wlp.p}`;
  document.getElementById("retainStat").textContent = `Retained: ${audit.retained_so_far}/${n} (${retPct}%)`;
  document.getElementById("devStat").textContent = `Changed: ${audit.deviations} (${devPct}%)`;
}

function render() {
  const s = state.settled;
  const a = state.audit;
  const h = state.currentHand;
  if (!h && !s) return;

  if (mode === "bot" && s) {
    document.getElementById("bigHandNum").textContent = `#${s.hand_num}`;
    const fp = document.getElementById("filterPill");
    fp.className = `pill ${s.retained ? "p-gold" : "p-stone"}`;
    fp.textContent = s.retained ? "RETAINED" : "DEAD HAND (=0)";
    document.getElementById("prefixPill").textContent = `Discards: ${s.prefix_count}`;
    document.getElementById("hiloPill").textContent = `Hi-Lo TC: ${s.hilo_tc >= 0 ? "+" : ""}${s.hilo_tc.toFixed(1)}`;
    document.getElementById("basicPill").textContent = `Bot: ${s.action.toUpperCase()}` +
      (s.deviated ? ` (DEVIATED +${s.realized_ev_gain.toFixed(2)})` : " (Basic)");
    document.getElementById("handScoreStrip").textContent =
      `Bin: ${a.hand_scores.binary.toFixed(1)} | PW: ${a.hand_scores.pw.toFixed(3)} | Filt: ${a.hand_scores.filtered.toFixed(3)}`;

    const sp = s.sprites;
    document.getElementById("dealerCardsRow").innerHTML =
      cardSpriteHTML(sp.dealer_up, false) +
      cardSpriteHTML(sp.dealer_hole, false, s.deviated) +
      s.dealer_extra.map(c => cardSpriteHTML(c, false)).join("");
    document.getElementById("dealerTotalPill").textContent = `Total: ${s.dealer_total}`;

    document.getElementById("playerCardsRow").innerHTML =
      sp.player.map(c => cardSpriteHTML(c, false)).join("") +
      s.player_extra.map(c => cardSpriteHTML(c, false)).join("");
    document.getElementById("playerTotalPill").textContent = `Total: ${s.player_soft ? "Soft " : "Hard "}${s.player_total}`;

    const rb = document.getElementById("resultBanner");
    rb.classList.remove("hidden");
    rb.className = `result-banner ${s.payoff > 0 ? "res-win" : (s.payoff < 0 ? "res-loss" : "res-push")}`;
    rb.textContent = s.payoff > 0 ? "WIN +$1" : (s.payoff < 0 ? "LOSS -$1" : "PUSH $0");
    document.getElementById("peekHintBox").classList.add("hidden");
    renderRankTable(s.ranks);
  } else if (h) {
    document.getElementById("bigHandNum").textContent = `#${h.hand_num}`;
    const fp = document.getElementById("filterPill");
    fp.className = `pill ${h.retained ? "p-gold" : "p-stone"}`;
    fp.textContent = h.retained ? "RETAINED" : "DEAD HAND (=0)";
    document.getElementById("prefixPill").textContent = `Discards: ${h.prefix_count}`;
    document.getElementById("hiloPill").textContent = `Hi-Lo TC: ${h.hilo_tc >= 0 ? "+" : ""}${h.hilo_tc.toFixed(1)}`;
    document.getElementById("basicPill").textContent = `Basic: ${h.basic_action.toUpperCase()}`;

    const faceDown = !s && !state.peeked;
    document.getElementById("dealerCardsRow").innerHTML =
      cardSpriteHTML(h.dealer_up, false) +
      cardSpriteHTML(h.dealer_hole, faceDown, state.peeked && !s) +
      (s && s.dealer_extra ? s.dealer_extra.map(c => cardSpriteHTML(c, false)).join("") : "");
    document.getElementById("dealerTotalPill").textContent = s
      ? `Total: ${s.dealer_total}`
      : (state.peeked ? `Peeked: ${h.dealer_hole.label}` : `Upcard: ${h.dealer_up.label}`);

    document.getElementById("playerCardsRow").innerHTML =
      h.player.map(c => cardSpriteHTML(c, false)).join("") +
      (s && s.player_extra ? s.player_extra.map(c => cardSpriteHTML(c, false)).join("") : "");
    const pTot = s ? s.player_total : h.total;
    const pSoft = s ? s.player_soft : h.is_soft;
    document.getElementById("playerTotalPill").textContent = `Total: ${pSoft ? "Soft " : "Hard "}${pTot}`;

    const ph = document.getElementById("peekHintBox");
    if (state.peeked && !s) {
      ph.classList.remove("hidden");
      ph.textContent = `PEEK EV: Q(hit)=${h.hole_ev_hit.toFixed(3)} vs Q(stand)=${h.hole_ev_stand.toFixed(3)} -> ${h.best_hole_action.toUpperCase()}`;
    } else {
      ph.classList.add("hidden");
    }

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
      document.getElementById("handScoreStrip").textContent = mode === "bot"
        ? "Click STEP or AUTO-PLAY to deal & decide live!"
        : "Awaiting HIT or STAND...";
    }
    renderRankTable(h.ranks);
  }

  renderSidebar(a);
  if (a) {
    const fBin = a.first_flag_hand.binary;
    const fHyb = a.first_flag_hand.hybrid;
    const notes = [];
    if (fHyb) notes.push(`Hybrid 1st @ #${fHyb}`);
    if (fBin) notes.push(`Binary 1st @ #${fBin}`);
    document.getElementById("flagSummaryNote").textContent = notes.join(" · ");

    const hm = cfg.histMethod;
    const exc = a.exceedances ? a.exceedances[hm] : 0;
    const pv = a.p_values[hm];
    document.getElementById("histTailReadout").textContent =
      `Tail: ${exc} / ${a.B} -> p = ${pv.toFixed(4)}`;

    const maxN = cfg.targetN > 0 ? Math.max(cfg.targetN, a.p_history.length) : Math.max(25, a.p_history.length);
    renderPChart(a.p_history, maxN, a.alpha, a.first_flag_hand);
    renderHistChart(a.histograms[hm], hm);
  } else {
    document.getElementById("flagSummaryNote").textContent = "";
    document.getElementById("histTailReadout").textContent = `Tail: 0 / ${cfg.B}`;
    document.getElementById("pChart").innerHTML = "";
    document.getElementById("histChart").innerHTML = "";
  }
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

function renderPChart(pts, maxN, alpha, firstFlags) {
  const svg = document.getElementById("pChart");
  const W = 640, H = 146, L = 42, R = 16, T = 10, B = 22;
  const pw = W - L - R, ph = H - T - B;
  const xMap = h => L + ((h - 1) / Math.max(1, maxN - 1)) * pw;
  const yMap = p => T + (1 - Math.max(0, Math.min(1, p))) * ph;
  let out = "";
  [0.05, 0.25, 0.5, 0.75, 1.0].forEach(y => {
    const yy = yMap(y).toFixed(1);
    const isA = Math.abs(y - alpha) < 1e-6;
    out += `<line x1="${L}" y1="${yy}" x2="${W-R}" y2="${yy}" stroke="${isA ? "#ff4c40" : "#243042"}" stroke-width="${isA ? 1.8 : 1}" ${isA ? 'stroke-dasharray="5 4"' : ""}/>`;
    out += `<text x="${L-6}" y="${parseFloat(yy)+3.5}" fill="${isA ? "#ff8a80" : "#9db0c9"}" font-size="10" text-anchor="end">${y.toFixed(2)}</text>`;
  });
  ["binary", "hybrid"].forEach(m => {
    const fh = firstFlags && firstFlags[m];
    if (fh && fh <= maxN) {
      const fx = xMap(fh).toFixed(1);
      out += `<line x1="${fx}" y1="${T}" x2="${fx}" y2="${T+ph}" stroke="${COLORS[m]}" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.75"/>`;
    }
  });
  ["binary", "pw", "filtered", "hybrid"].forEach(m => {
    const linePts = pts.map(pt => `${xMap(pt.hand).toFixed(1)},${yMap(pt[m]).toFixed(1)}`).join(" ");
    out += `<polyline fill="none" stroke="${COLORS[m]}" stroke-width="${m === "hybrid" ? 2.6 : 1.8}" points="${linePts}"/>`;
    const last = pts[pts.length - 1];
    out += `<circle cx="${xMap(last.hand).toFixed(1)}" cy="${yMap(last[m]).toFixed(1)}" r="3.5" fill="${COLORS[m]}"/>`;
  });
  out += `<text x="${W/2}" y="${H-5}" fill="#9db0c9" font-size="10" text-anchor="middle">Live Audited Hands (${pts.length}${cfg.targetN > 0 ? " / " + cfg.targetN : ""})</text>`;
  svg.innerHTML = out;
}

function renderHistChart(hist, method) {
  const svg = document.getElementById("histChart");
  const W = 540, H = 146, L = 24, R = 14, T = 24, B = 22;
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
    const fill = tail ? "rgba(255,76,64,0.82)" : (method === "hybrid" ? "rgba(56,211,153,0.52)" : "rgba(0,157,255,0.52)");
    out += `<rect x="${x0.toFixed(1)}" y="${(T+ph-bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" fill="${fill}" rx="1.5"/>`;
  }
  const ox = xMap(hist.observed).toFixed(1);
  out += `<line x1="${ox}" y1="${T-6}" x2="${ox}" y2="${T+ph}" stroke="#ffaa00" stroke-width="2.4" stroke-dasharray="5 3"/>`;
  out += `<text x="${Math.min(W-65, Math.max(L+45, parseFloat(ox)))}" y="${13}" fill="#ffaa00" font-size="10.5" font-weight="800" text-anchor="middle">T_real = ${hist.observed.toFixed(2)}</text>`;
  out += `<text x="${W/2}" y="${H-5}" fill="#9db0c9" font-size="10" text-anchor="middle">Null Resamples (Red tail = T_b >= T_real)</text>`;
  svg.innerHTML = out;
}

// Event Bindings
document.getElementById("modePlayBtn").onclick = () => setMode("play");
document.getElementById("modeBotBtn").onclick = () => setMode("bot");
document.getElementById("newRunBtn").onclick = startFreshLiveSession;
document.getElementById("hitBtn").onclick = () => playHuman("hit");
document.getElementById("standBtn").onclick = () => playHuman("stand");
document.getElementById("peekBtn").onclick = () => { if (mode === "play" && !state.settled) { state.peeked = !state.peeked; render(); } };
document.getElementById("nextHandBtn").onclick = advanceHumanHand;

document.getElementById("botStepBtn").onclick = () => stepLiveBotBatch(cfg.stepSize);
document.getElementById("botAutoBtn").onclick = toggleAuto;

document.querySelectorAll(".bot-pill").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".bot-pill").forEach(b => b.classList.remove("chip-active"));
    btn.classList.add("chip-active");
    cfg.botKey = btn.dataset.bot;
    cfg.isHonest = btn.dataset.honest === "1";
    updateKnobUI();
    startFreshLiveSession();
  };
});

function cycleKnob(delta) {
  if (cfg.isHonest) return;
  cfg.knobIdx = (cfg.knobIdx + delta + KNOB_VALUES.length) % KNOB_VALUES.length;
  updateKnobUI();
  startFreshLiveSession();
}
document.getElementById("knobMinus").onclick = () => { if (!cfg.isHonest && cfg.knobIdx > 0) cycleKnob(-1); };
document.getElementById("knobPlus").onclick = () => { if (!cfg.isHonest && cfg.knobIdx < KNOB_VALUES.length - 1) cycleKnob(1); };
document.getElementById("knobSvg").onclick = () => cycleKnob(1);

document.querySelectorAll("#stepSizeGroup button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("#stepSizeGroup button").forEach(b => b.classList.remove("seg-blue"));
    btn.classList.add("seg-blue");
    cfg.stepSize = parseInt(btn.dataset.step, 10);
  };
});
document.querySelectorAll("#speedGroup button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("#speedGroup button").forEach(b => b.classList.remove("seg-on"));
    btn.classList.add("seg-on");
    cfg.speedMs = parseInt(btn.dataset.ms, 10);
  };
});
document.querySelectorAll("#targetNGroup button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("#targetNGroup button").forEach(b => b.classList.remove("seg-on"));
    btn.classList.add("seg-on");
    cfg.targetN = parseInt(btn.dataset.n, 10);
    document.getElementById("targetDonePill").classList.add("hidden");
    render();
  };
});
document.querySelectorAll("#histSegGroup button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("#histSegGroup button").forEach(b => b.classList.remove("seg-on"));
    btn.classList.add("seg-on");
    cfg.histMethod = btn.dataset.m;
    render();
  };
});
document.querySelectorAll(".swatch").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".swatch").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    cfg.back = btn.dataset.back;
    render();
  };
});
document.querySelectorAll("#bSegGroup button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("#bSegGroup button").forEach(b => b.classList.remove("seg-on"));
    btn.classList.add("seg-on");
    cfg.B = parseInt(btn.dataset.b, 10);
    startFreshLiveSession();
  };
});
document.getElementById("hcToggleBtn").onclick = () => {
  cfg.highContrast = !cfg.highContrast;
  const btn = document.getElementById("hcToggleBtn");
  btn.textContent = cfg.highContrast ? "ON" : "OFF";
  btn.classList.toggle("chip-active", cfg.highContrast);
  render();
};

document.getElementById("settingsBtn").onclick = () => {
  document.getElementById("settingsPopover").classList.toggle("hidden");
};
document.getElementById("openEvBtn").onclick = () => {
  document.getElementById("evModal").classList.remove("hidden");
};
document.getElementById("closeEvBtn").onclick = () => {
  document.getElementById("evModal").classList.add("hidden");
};

document.addEventListener("keydown", e => {
  if (mode !== "play" || e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "h" && !state.settled) playHuman("hit");
  else if (k === "s" && !state.settled) playHuman("stand");
  else if (k === "p" && !state.settled) { state.peeked = !state.peeked; render(); }
  else if (k === " " && state.settled) { e.preventDefault(); advanceHumanHand(); }
});

updateKnobUI();
startFreshLiveSession();
</script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the simplified 100% live Balatro UI, sprites, and API."""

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

            if self.path == "/api/live/new":
                LIVE_SESSIONS.clear()
                seed_arg = req.get("seed", None)
                sess = PlaySession(
                    seed=None if seed_arg is None else int(seed_arg),
                    B=int(req.get("B", 499)),
                )
                LIVE_SESSIONS[sess.session_id] = sess
                self._send_json({
                    "session_id": sess.session_id,
                    "seed": sess.seed,
                    "B": sess.B,
                    "hand": sess.current_hand_payload,
                })
            elif self.path == "/api/live/act":
                sid = str(req.get("session_id", ""))
                sess = LIVE_SESSIONS.get(sid)
                if sess is None:
                    self._send_json({"error": "Unknown session_id"}, status=HTTPStatus.NOT_FOUND)
                    return
                payload = sess.act(
                    action=str(req.get("action", "stand")),
                    peeked=bool(req.get("peeked", False)),
                )
                self._send_json(payload)
            elif self.path == "/api/live/bot_step":
                sid = str(req.get("session_id", ""))
                sess = LIVE_SESSIONS.get(sid)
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
    print(f"Balatro Live CRT Demo running at {url} (Ctrl+C to stop)", flush=True)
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
