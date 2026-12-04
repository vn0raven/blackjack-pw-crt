"""Unit and HTTP integration tests for simplified 100% live tools/live_demo.py."""

from http.server import ThreadingHTTPServer
import json
import threading
import unittest
import urllib.request

import numpy as np

from src.bots import TIE_TOLERANCE
from src.hybrid_stealth_experiment import score_session
from tools.live_demo import LIVE_SESSIONS, DemoHandler, PlaySession


class TestLiveDemo(unittest.TestCase):
    def test_fresh_random_seeds_are_generated_and_not_retained(self) -> None:
        s1 = PlaySession(B=99)
        s2 = PlaySession(B=99)
        self.assertNotEqual(s1.session_id, s2.session_id)
        self.assertNotEqual(s1.seed, s2.seed)

    def test_play_session_act_matches_score_session(self) -> None:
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

    def test_http_live_endpoints_and_non_retention(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("Balatro Live CRT Auditor", html)
                self.assertNotIn("<select", html.lower())

            for asset in ("balatro_deck.png", "balatro_backs.png"):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/assets/{asset}") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Content-Type"), "image/png")
                    self.assertGreater(len(resp.read()), 10000)

            def post(path: str, body: dict) -> dict:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    self.assertEqual(r.status, 200)
                    return json.loads(r.read().decode("utf-8"))

            d1 = post("/api/live/new", {"B": 99})
            sid1 = d1["session_id"]
            self.assertEqual(d1["hand"]["hand_num"], 1)

            act_out = post("/api/live/act", {"session_id": sid1, "action": "stand", "peeked": True})
            self.assertEqual(act_out["settled"]["hand_num"], 1)

            bot_out = post("/api/live/bot_step", {"session_id": sid1, "bot_key": "stealth_threshold", "param": 0.25})
            self.assertEqual(bot_out["settled"]["hand_num"], 2)
            B = bot_out["audit"]["B"]
            for m in ("binary", "pw", "filtered", "hybrid"):
                k = bot_out["audit"]["exceedances"][m]
                self.assertAlmostEqual(bot_out["audit"]["p_values"][m], round((1 + k) / (B + 1), 4), places=4)

            # Starting a new live session discards the old one (not retained)
            d2 = post("/api/live/new", {"B": 99})
            self.assertNotEqual(d1["seed"], d2["seed"])
            self.assertEqual(len(LIVE_SESSIONS), 1)
            self.assertNotIn(sid1, LIVE_SESSIONS)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
