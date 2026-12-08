"""Unit and smoke verification tests for src.hybrid_stealth_experiment."""

import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.bots import BasicStrategyBot
from src.crt import build_score_matrices, sample_hole_rank_matrix
from src.ev_engine import EVEngine
from src.hybrid_stealth_experiment import (
    METHODS,
    StealthThresholdBot,
    _session_null_moments,
    execute,
    score_session,
)
from src.simulator import deal_audited_hand, get_peek_conditioned_probs


class TestHybridStealthExperiment(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = EVEngine()
        self.rng = np.random.default_rng(12345)
        self.hands = [deal_audited_hand(self.rng, 0, 25) for _ in range(30)]
        self.tables = [self.engine.conditional_ev_table(h.public_state) for h in self.hands]

    def test_stealth_threshold_bot_behavior(self) -> None:
        inf_bot = StealthThresholdBot(float("inf"))
        basic = BasicStrategyBot()
        for hand, table in zip(self.hands, self.tables):
            rec = inf_bot.evaluate_hand(hand, table)
            self.assertEqual(rec.action, basic.choose_action(hand.public_state))
            self.assertFalse(rec.differed_from_honest)
            self.assertFalse(rec.hole_accessed)

        delta = 0.25
        bot = StealthThresholdBot(delta)
        for hand, table in zip(self.hands, self.tables):
            rec = bot.evaluate_hand(hand, table)
            honest = basic.choose_action(hand.public_state)
            q = table[hand.dealer_hole]
            best = "hit" if q["hit"] > q["stand"] else "stand"
            gain = q[best] - q[honest]
            if best != honest and gain >= delta:
                self.assertEqual(rec.action, best)
                self.assertTrue(rec.differed_from_honest)
            else:
                self.assertEqual(rec.action, honest)
                self.assertFalse(rec.differed_from_honest)

    def test_analytical_null_moments_match_monte_carlo(self) -> None:
        records = [
            StealthThresholdBot(float("inf")).evaluate_hand(h, t)
            for h, t in zip(self.hands, self.tables)
        ]
        binary, pw, _ = build_score_matrices(records, self.tables, 1e-9)
        probs_matrix = np.vstack([
            get_peek_conditioned_probs(r.public_state.unseen_counts, r.public_state.dealer_upcard)
            for r in records
        ])
        mu_bin, std_bin = _session_null_moments(probs_matrix, binary)
        mu_pw, std_pw = _session_null_moments(probs_matrix, pw)

        B = 20000
        resamples = sample_hole_rank_matrix(
            [r.public_state for r in records], B, np.random.default_rng(99)
        )
        row_ids = np.arange(len(records))[:, None]
        t_bin = binary[row_ids, resamples].sum(axis=0)
        t_pw = pw[row_ids, resamples].sum(axis=0)

        self.assertAlmostEqual(mu_bin, float(np.mean(t_bin)), delta=0.05)
        self.assertAlmostEqual(std_bin, float(np.std(t_bin)), delta=0.05)
        self.assertAlmostEqual(mu_pw, float(np.mean(t_pw)), delta=0.05)
        self.assertAlmostEqual(std_pw, float(np.std(t_pw)), delta=0.05)

    def test_score_session_p_value_grid_and_degenerate_zero_retained(self) -> None:
        records = [
            StealthThresholdBot(0.25).evaluate_hand(h, t)
            for h, t in zip(self.hands, self.tables)
        ]
        B = 99
        resamples = sample_hole_rank_matrix(
            [r.public_state for r in records], B, np.random.default_rng(7)
        )
        settings = {"alpha": 0.05, "binary_tie_tolerance": 1e-9}
        scores = score_session(records, self.tables, resamples, settings)
        for m in METHODS:
            p = scores[f"{m}_p"]
            grid = p * (B + 1)
            self.assertTrue(1 <= grid <= B + 1)
            self.assertTrue(math.isclose(grid, round(grid), abs_tol=1e-9))
            self.assertEqual(scores[f"{m}_flag"], int(p <= 0.05))

        degen_tables = [
            {rank: {"hit": 0.5, "stand": -0.5} for rank in table}
            for table in self.tables
        ]
        degen_scores = score_session(records, degen_tables, resamples, settings)
        self.assertEqual(degen_scores["retained_hands"], 0)
        self.assertEqual(degen_scores["filtered_p"], 1.0)
        self.assertEqual(degen_scores["norm_pw_p"], 1.0)
        self.assertEqual(degen_scores["hybrid_p"], 1.0)

    def test_calibration_gate_and_final_smoke_run(self) -> None:
        tmpdir = Path(tempfile.mkdtemp(prefix="hybrid_cal_final_"))
        cal_out = tmpdir / "cal"
        revise_cal = tmpdir / "revise_cal"
        final_out = tmpdir / "final"
        try:
            cal_manifest = execute(
                mode="calibration",
                output=cal_out,
                workers=2,
                batches=2,
                resamples_count=49,
                seed_override=1001,
                allow_dirty=True,
            )
            self.assertEqual(cal_manifest["conditions"], 12)
            self.assertEqual(cal_manifest["rows"], 24)
            cal_json = json.loads((cal_out / "calibration.json").read_text(encoding="utf-8"))
            self.assertIn(cal_json["decision"], {"GO", "REVISE"})
            self.assertEqual(len(cal_json["checks"]), 60)

            # Force a GO calibration file for smoke testing the final runner without touching 907303
            revise_cal.mkdir()
            (revise_cal / "calibration.json").write_text(
                json.dumps({"decision": "REVISE"}), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                execute(
                    mode="final",
                    output=final_out,
                    workers=2,
                    batches=2,
                    resamples_count=49,
                    calibration_results=revise_cal,
                    seed_override=1002,
                )

            (cal_out / "calibration.json").write_text(
                json.dumps({"decision": "GO"}), encoding="utf-8"
            )
            final_manifest = execute(
                mode="final",
                output=final_out,
                workers=2,
                batches=2,
                resamples_count=49,
                calibration_results=cal_out,
                seed_override=1002,
                allow_dirty=True,
            )
            self.assertEqual(final_manifest["status"], "complete")
            self.assertEqual(final_manifest["conditions"], 68)
            self.assertEqual(final_manifest["rows"], 136)
            self.assertTrue((final_out / "paired_sessions.csv").exists())
            self.assertTrue((final_out / "conditions.csv").exists())
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_clean_git_tree_guard(self) -> None:
        tmpdir = Path(tempfile.mkdtemp(prefix="hybrid_dirty_guard_"))
        cal_dir = tmpdir / "cal"
        cal_dir.mkdir()
        (cal_dir / "calibration.json").write_text(
            json.dumps({"decision": "GO"}), encoding="utf-8"
        )
        try:
            with patch(
                "src.hybrid_stealth_experiment._git",
                side_effect=lambda *args: " M src/hybrid_stealth_experiment.py" if args[0] == "status" else "deadbeef",
            ):
                with self.assertRaises(ValueError):
                    execute(
                        mode="calibration",
                        output=tmpdir / "out_cal",
                        workers=1,
                        batches=1,
                        resamples_count=19,
                        seed_override=1003,
                    )
                with self.assertRaises(ValueError):
                    execute(
                        mode="final",
                        output=tmpdir / "out_final",
                        workers=1,
                        batches=1,
                        resamples_count=19,
                        calibration_results=cal_dir,
                        seed_override=1004,
                    )

            with patch(
                "src.hybrid_stealth_experiment._git",
                side_effect=lambda *args: " M src/hybrid_stealth_experiment.py" if args[0] == "status" else "deadbeef",
            ):
                manifest = execute(
                    mode="calibration",
                    output=tmpdir / "out_cal_allow",
                    workers=1,
                    batches=1,
                    resamples_count=19,
                    seed_override=1005,
                    allow_dirty=True,
                )
                self.assertEqual(manifest["status"], "complete")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
