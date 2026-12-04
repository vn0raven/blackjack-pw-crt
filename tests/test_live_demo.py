"""Unit and HTTP integration tests for Balatro-themed tools/live_demo.py."""

from http.server import ThreadingHTTPServer
import json
import threading
import unittest
import urllib.request

import numpy as np

from src.bots import TIE_TOLERANCE
from src.crt import sample_hole_rank_matrix
from src.ev_engine import EVEngine
from src.hybrid_stealth_experiment import StealthThresholdBot, score_session
from src.simulator import deal_audited_hand
from tools.live_demo import (
    PLAY_SESSIONS,
    PRESETS,
    DemoHandler,
    PlaySession,
    build_demo_session,
)


class TestLiveDemo(unittest.TestCase):
    def test_prefix_p_values_match_score_session(self) -> None:
        N, B, seed = 50, 199, 6
        demo = build_demo_session(
            bot_key="stealth_threshold", param=0.25, N=N, B=B, seed=seed
        )
        d_rng, _, c_rng = [
            np.random.default_rng(s) for s in np.random.SeedSequence([seed, 0]).spawn(3)
        ]
        hands = [deal_audited_hand(d_rng, 0, 25) for _ in range(N)]
        eng = EVEngine()
        tables = [eng.conditional_ev_table(h.public_state) for h in hands]
        resamples = sample_hole_rank_matrix([h.public_state for h in hands], B, c_rng)
        bot = StealthThresholdBot(0.25)
        records = [bot.evaluate_hand(h, t) for h, t in zip(hands, tables, strict=True)]
        settings = {"alpha": 0.05, "binary_tie_tolerance": TIE_TOLERANCE}

        for t in (1, 10, 25, 50):
            expected = score_session(records[:t], tables[:t], resamples[:t], settings)
            actual = demo["steps"][t - 1]["p_values"]
            for m in ("binary", "pw", "filtered", "hybrid"):
                self.assertAlmostEqual(actual[m], round(float(expected[f"{m}_p"]), 4), places=4)

    def test_presets_demonstrate_intended_regimes(self) -> None:
        honest = build_demo_session(**{
            k: PRESETS["honest_counter"][k] for k in ("bot_key", "param", "N", "B", "seed")
        })
        for m in ("binary", "pw", "filtered", "hybrid"):
            self.assertGreater(honest["summary"]["final_p"][m], 0.05)

        unif = build_demo_session(**{
            k: PRESETS["uniform_25"][k] for k in ("bot_key", "param", "N", "B", "seed")
        })
        self.assertLessEqual(unif["summary"]["final_p"]["binary"], 0.05)
        self.assertLessEqual(unif["summary"]["final_p"]["hybrid"], 0.05)
        self.assertGreater(unif["summary"]["final_p"]["pw"], 0.05)

        stealth = build_demo_session(**{
            k: PRESETS["stealth_025"][k] for k in ("bot_key", "param", "N", "B", "seed")
        })
        first = stealth["summary"]["first_flag_hand"]
        self.assertIsNotNone(first["hybrid"])
        self.assertIsNotNone(first["binary"])
        self.assertLess(first["hybrid"], first["binary"])

    def test_play_session_incremental_matches_score_session(self) -> None:
        sess = PlaySession(seed=42, B=199)
        settings = {"alpha": 0.05, "binary_tie_tolerance": TIE_TOLERANCE}
        for step in range(5):
            action = "hit" if step % 2 == 0 else "stand"
            out = sess.act(action=action, peeked=(step == 1))
            self.assertIn(out["settled"]["payoff"], (-1, 0, 1))
            resamples_mat = np.vstack(sess.resamples_rows)
            expected = score_session(sess.records, sess.tables, resamples_mat, settings)
            actual = out["audit"]["p_values"]
            for m in ("binary", "pw", "filtered", "hybrid"):
                self.assertAlmostEqual(actual[m], round(float(expected[f"{m}_p"]), 4), places=4)

    def test_live_bot_step_matches_score_session(self) -> None:
        sess = PlaySession(seed=77, B=199)
        settings = {"alpha": 0.05, "binary_tie_tolerance": TIE_TOLERANCE}
        for _ in range(5):
            out = sess.bot_step(bot_key="stealth_threshold", param=0.25)
            self.assertEqual(out["settled"]["bot_key"], "stealth_threshold")
            self.assertIn(out["settled"]["payoff"], (-1, 0, 1))
            resamples_mat = np.vstack(sess.resamples_rows)
            expected = score_session(sess.records, sess.tables, resamples_mat, settings)
            actual = out["audit"]["p_values"]
            for m in ("binary", "pw", "filtered", "hybrid"):
                self.assertAlmostEqual(actual[m], round(float(expected[f"{m}_p"]), 4), places=4)

    def test_http_server_endpoints_and_assets(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("Balatro CRT Auditor", html)

            for asset in ("balatro_deck.png", "balatro_backs.png"):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/assets/{asset}") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Content-Type"), "image/png")
                    self.assertGreater(len(resp.read()), 10000)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/presets") as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("stealth_025", json.loads(resp.read().decode("utf-8")))

            # Test Play Mode HTTP endpoints
            new_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/play/new",
                data=json.dumps({"seed": 42, "B": 99}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(new_req) as resp:
                self.assertEqual(resp.status, 200)
                new_data = json.loads(resp.read().decode("utf-8"))
                sid = new_data["session_id"]
                self.assertIn(sid, PLAY_SESSIONS)
                self.assertEqual(new_data["hand"]["hand_num"], 1)

            act_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/play/act",
                data=json.dumps({"session_id": sid, "action": "stand", "peeked": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(act_req) as resp:
                self.assertEqual(resp.status, 200)
                act_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(act_data["settled"]["hand_num"], 1)
                self.assertEqual(act_data["next_hand"]["hand_num"], 2)

            bot_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/play/bot_step",
                data=json.dumps({
                    "session_id": sid,
                    "bot_key": "stealth_threshold",
                    "param": 0.25,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(bot_req) as resp:
                self.assertEqual(resp.status, 200)
                bot_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(bot_data["settled"]["hand_num"], 2)
                self.assertEqual(bot_data["settled"]["bot_key"], "stealth_threshold")
                self.assertEqual(bot_data["next_hand"]["hand_num"], 3)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
