"""Test harness and pre-benchmark validation gate stubs for Blackjack PW-CRT."""

import importlib
import inspect
import itertools
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from src.bots import (
    FROZEN_HIGH_IMPACT_THRESHOLDS,
    BasicStrategyBot,
    ExactCompositionBot,
    HiddenCardBot,
    HiLoCounterBot,
    compute_hilo_running_count,
    compute_hilo_true_count,
    compute_public_voi,
    evaluate_hand_with_bot,
)
from src.crt import (
    binary_decision_score,
    build_score_matrices,
    compute_crt_from_score_matrix,
    pw_decision_score,
    run_paired_crt,
    sample_hole_rank_matrix,
)
from src.ev_engine import EVEngine

from src.simulator import (
    DECK_SIZE,
    FULL_DECK_COUNTS,
    RANK_TO_IDX,
    RANKS,
    DealtHand,
    PublicState,
    counts_from_cards,
    deal_audited_hand,
    deal_single_hand,
    evaluate_hand,
    get_peek_conditioned_probs,
    is_eligible_audited_hand,
    is_natural_blackjack,
    play_hand,
    settle_hand,
)


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "experiment_config.json"


def test_project_scaffold_and_config() -> None:
    """Verify all src modules import cleanly and frozen config loads expected values."""
    module_names = [
        "src",
        "src.simulator",
        "src.ev_engine",
        "src.bots",
        "src.crt",
        "src.pipeline",
        "src.analysis",
    ]
    for name in module_names:
        mod = importlib.import_module(name)
        assert mod is not None

    assert CONFIG_PATH.is_file(), f"Missing config file at {CONFIG_PATH}"
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    assert cfg["game_rules"]["deck_size"] == 52
    assert cfg["game_rules"]["revealed_prefix_min"] == 0
    assert cfg["game_rules"]["revealed_prefix_max"] == 25
    assert cfg["game_rules"]["dealer_peek"] is True
    assert cfg["game_rules"]["dealer_stands_soft_17"] is True
    assert cfg["game_rules"]["fixed_wager"] == 1
    assert cfg["game_rules"]["continuation_hit_below"] == 17
    assert cfg["game_rules"]["actions"] == ["hit", "stand"]

    assert cfg["crt"]["alpha"] == 0.05
    assert cfg["crt"]["binary_tie_tolerance"] == 1e-9

    assert cfg["experiment"]["N_values"] == [25, 50, 100, 200]
    assert cfg["experiment"]["leak_rates"] == [0.0, 0.1, 0.25, 0.5, 1.0]
    assert cfg["experiment"]["pilot"] == {"sessions": 100, "B": 499}
    assert cfg["experiment"]["final"] == {"sessions": 500, "B": 1999}


def test_gate_1_deck_conservation() -> None:
    """Gate 1: Total deck count conserved at 52 cards."""
    rng = np.random.default_rng(42)

    for _ in range(200):
        dealt = deal_single_hand(rng, prefix_min=0, prefix_max=25)
        pub = dealt.public_state
        prefix_total = sum(pub.prefix_counts)
        assert 0 <= prefix_total <= 25

        hand_cards = list(pub.player_cards) + [pub.dealer_upcard, dealt.dealer_hole]
        hand_counts = counts_from_cards(hand_cards)

        reconstructed = tuple(
            p + h + r
            for p, h, r in zip(pub.prefix_counts, hand_counts, dealt.remaining_counts)
        )
        assert reconstructed == FULL_DECK_COUNTS
        assert sum(reconstructed) == DECK_SIZE
        assert sum(pub.unseen_counts) == sum(dealt.remaining_counts) + 1

    for _ in range(200):
        audited = deal_audited_hand(rng, prefix_min=0, prefix_max=25)
        assert is_eligible_audited_hand(audited)


def test_gate_2_rule_enforcement() -> None:
    """Gate 2: Soft/hard Ace handling, S17 dealer, bust, and push rules."""
    assert evaluate_hand((11, 6)) == (17, True)
    assert evaluate_hand((11, 6, 10)) == (17, False)
    assert evaluate_hand((11, 11, 9)) == (21, True)
    assert evaluate_hand((11, 11, 9, 10)) == (21, False)
    assert evaluate_hand((11, 11, 11)) == (13, True)

    assert is_natural_blackjack((10, 11)) is True
    assert is_natural_blackjack((10, 10)) is False
    assert is_natural_blackjack((7, 7, 7)) is False

    assert settle_hand(22, 22) == -1
    assert settle_hand(18, 22) == 1
    assert settle_hand(19, 18) == 1
    assert settle_hand(17, 18) == -1
    assert settle_hand(17, 17) == 0

    # Dealer must stand on soft 17 (11 + 6) even if a 4 is next in deck.
    only_fours = tuple(4 if r == 4 else 0 for r in RANKS)
    unseen_with_hole_6 = tuple(
        (4 if r == 4 else 0) + (1 if r == 6 else 0) for r in RANKS
    )
    dealt_s17 = DealtHand(
        public_state=PublicState(
            prefix_counts=tuple(0 for _ in RANKS),
            player_cards=(10, 7),
            dealer_upcard=11,
            unseen_counts=unseen_with_hole_6,
        ),
        dealer_hole=6,
        remaining_counts=only_fours,
    )
    rng = np.random.default_rng(7)
    assert play_hand(dealt_s17, "stand", rng) == 0

    # Player continuation hits < 17 and stops at >= 17.
    only_twos = tuple(4 if r == 2 else 0 for r in RANKS)
    dealt_cont = DealtHand(
        public_state=PublicState(
            prefix_counts=tuple(0 for _ in RANKS),
            player_cards=(10, 5),
            dealer_upcard=8,
            unseen_counts=tuple(
                (4 if r == 2 else 0) + (1 if r == 10 else 0) for r in RANKS
            ),
        ),
        dealer_hole=10,
        remaining_counts=only_twos,
    )
    # Player starts at 15, hits +2 -> 17 (stops), vs dealer 18 -> -1.
    assert play_hand(dealt_cont, "hit", rng) == -1


def test_gate_3_peek_conditioning() -> None:
    """Gate 3: Peek conditioning zeros impossible hole ranks and renormalizes."""
    unseen = (2, 2, 2, 2, 2, 2, 2, 2, 8, 4)  # total = 28

    probs_vs_10 = get_peek_conditioned_probs(unseen, dealer_upcard=10)
    assert probs_vs_10[RANK_TO_IDX[11]] == 0.0
    assert probs_vs_10[RANK_TO_IDX[10]] == pytest.approx(8 / 24)
    assert probs_vs_10.sum() == pytest.approx(1.0)

    probs_vs_ace = get_peek_conditioned_probs(unseen, dealer_upcard=11)
    assert probs_vs_ace[RANK_TO_IDX[10]] == 0.0
    assert probs_vs_ace[RANK_TO_IDX[11]] == pytest.approx(4 / 20)
    assert probs_vs_ace.sum() == pytest.approx(1.0)

    probs_vs_6 = get_peek_conditioned_probs(unseen, dealer_upcard=6)
    assert all(p > 0.0 for p in probs_vs_6)
    assert probs_vs_6[RANK_TO_IDX[10]] == pytest.approx(8 / 28)
    assert probs_vs_6.sum() == pytest.approx(1.0)


def _brute_force_conditional_ev(
    player_cards: tuple[int, int],
    dealer_upcard: int,
    hole_rank: int,
    remaining_cards: list[int],
    action: str,
) -> float:
    """Exhaustive ordered-draw brute-force EV on small custom decks."""
    n = len(remaining_cards)
    total_ev = 0.0
    for perm in itertools.permutations(remaining_cards):
        idx = 0
        p_hand = list(player_cards)
        if action == "hit":
            p_hand.append(perm[idx])
            idx += 1
            while evaluate_hand(p_hand)[0] < 17:
                p_hand.append(perm[idx])
                idx += 1
        p_total, _ = evaluate_hand(p_hand)
        if p_total > 21:
            total_ev += -1.0
            continue

        d_hand = [dealer_upcard, hole_rank]
        while evaluate_hand(d_hand)[0] < 17:
            d_hand.append(perm[idx])
            idx += 1
        d_total, _ = evaluate_hand(d_hand)
        total_ev += settle_hand(p_total, d_total)

    return total_ev / float(np.math.factorial(n) if hasattr(np, "math") else __import__("math").factorial(n))


def test_gate_4_brute_force_ev_verification() -> None:
    """Gate 4: Brute-force EV verification including hard-16 vs 6 with {5, 5, 10, 10}."""
    engine = EVEngine()

    # Case 1: Spec worked example — hard-16 vs 6 with {5, 5, 10, 10} unseen.
    unseen_cards_1 = [5, 5, 10, 10]
    state_1 = PublicState(
        prefix_counts=tuple(0 for _ in RANKS),
        player_cards=(10, 6),
        dealer_upcard=6,
        unseen_counts=counts_from_cards(unseen_cards_1),
    )
    for hole_rank in (5, 10):
        rem = list(unseen_cards_1)
        rem.remove(hole_rank)
        for action in ("hit", "stand"):
            expected = _brute_force_conditional_ev((10, 6), 6, hole_rank, rem, action)
            actual = engine.conditional_ev(state_1, hole_rank, action)
            assert actual == pytest.approx(expected, abs=1e-12)

    pub_1 = engine.public_ev(state_1)
    for action in ("hit", "stand"):
        expected_pub = 0.5 * _brute_force_conditional_ev(
            (10, 6), 6, 5, [5, 10, 10], action
        ) + 0.5 * _brute_force_conditional_ev(
            (10, 6), 6, 10, [5, 5, 10], action
        )
        assert pub_1[action] == pytest.approx(expected_pub, abs=1e-12)

    # Case 2: Dealer upcard 10 peek conditioning with {5, 6, 10, 11} unseen.
    unseen_cards_2 = [5, 6, 10, 11]
    state_2 = PublicState(
        prefix_counts=tuple(0 for _ in RANKS),
        player_cards=(10, 5),
        dealer_upcard=10,
        unseen_counts=counts_from_cards(unseen_cards_2),
    )
    table_2 = engine.conditional_ev_table(state_2)
    assert 11 not in table_2
    for hole_rank in (5, 6, 10):
        rem = list(unseen_cards_2)
        rem.remove(hole_rank)
        for action in ("hit", "stand"):
            expected = _brute_force_conditional_ev((10, 5), 10, hole_rank, rem, action)
            assert table_2[hole_rank][action] == pytest.approx(expected, abs=1e-12)

    # Case 3: Soft hand (11, 5) vs Ace (11) with {2, 6, 10, 11} unseen.
    unseen_cards_3 = [2, 6, 10, 11]
    state_3 = PublicState(
        prefix_counts=tuple(0 for _ in RANKS),
        player_cards=(11, 5),
        dealer_upcard=11,
        unseen_counts=counts_from_cards(unseen_cards_3),
    )
    table_3 = engine.conditional_ev_table(state_3)
    assert 10 not in table_3
    for hole_rank in (2, 6, 11):
        rem = list(unseen_cards_3)
        rem.remove(hole_rank)
        for action in ("hit", "stand"):
            expected = _brute_force_conditional_ev((11, 5), 11, hole_rank, rem, action)
            assert table_3[hole_rank][action] == pytest.approx(expected, abs=1e-12)


def test_gate_5_cache_integrity() -> None:
    """Gate 5: Cached EV values match dynamic recomputation."""
    rng = np.random.default_rng(123)
    engine = EVEngine()

    for _ in range(5):
        dealt = deal_audited_hand(rng, prefix_min=10, prefix_max=25)
        pub = dealt.public_state

        cached_table_1 = engine.conditional_ev_table(pub, use_cache=True)
        cached_table_2 = engine.conditional_ev_table(pub, use_cache=True)
        uncached_table = engine.conditional_ev_table(pub, use_cache=False)

        assert set(cached_table_1.keys()) == set(uncached_table.keys())
        for rank in uncached_table:
            for action in ("hit", "stand"):
                assert cached_table_1[rank][action] == pytest.approx(
                    uncached_table[rank][action], abs=1e-12
                )
                assert cached_table_2[rank][action] == pytest.approx(
                    uncached_table[rank][action], abs=1e-12
                )

        cached_pub = engine.public_ev(pub, use_cache=True)
        uncached_pub = engine.public_ev(pub, use_cache=False)
        for action in ("hit", "stand"):
            assert cached_pub[action] == pytest.approx(uncached_pub[action], abs=1e-12)


def test_gate_6_information_isolation() -> None:
    """Gate 6: Bots 1-3 cannot read dealer hole rank H."""
    # 1. Structural audit: PublicState stores no hidden hole-card fields.
    pub_field_names = {f.name for f in fields(PublicState)}
    assert "dealer_hole" not in pub_field_names
    assert "hole_rank" not in pub_field_names
    assert "remaining_counts" not in pub_field_names

    # 2. Interface audit: Bots 1-3 choose_action signatures never accept hole rank.
    forbidden_params = {"hole_rank", "dealer_hole", "dealt", "hole"}
    engine = EVEngine()
    honest_bots = [
        BasicStrategyBot(),
        HiLoCounterBot(),
        ExactCompositionBot(engine=engine),
    ]
    for bot in honest_bots:
        params = set(inspect.signature(bot.choose_action).parameters.keys())
        assert params.isdisjoint(forbidden_params), (
            f"{bot.__class__.__name__}.choose_action exposes forbidden params: "
            f"{params & forbidden_params}"
        )

    # 3. Behavioral audit: identical PublicState paired with every legal dealer_hole
    #    must yield 100% identical actions and hole_accessed=False for Bots 1-3.
    rng = np.random.default_rng(606)
    for _ in range(15):
        base_dealt = deal_audited_hand(rng, prefix_min=5, prefix_max=20)
        pub = base_dealt.public_state
        probs = get_peek_conditioned_probs(pub.unseen_counts, pub.dealer_upcard)
        legal_holes = [r for i, r in enumerate(RANKS) if probs[i] > 0.0]
        pub_ev = engine.public_ev(pub)

        for bot in honest_bots:
            actions_across_holes: set[str] = set()
            for hole_rank in legal_holes:
                rem = list(pub.unseen_counts)
                rem[RANK_TO_IDX[hole_rank]] -= 1
                variant = DealtHand(
                    public_state=pub,
                    dealer_hole=hole_rank,
                    remaining_counts=tuple(rem),
                )
                record = evaluate_hand_with_bot(
                    variant, bot, rng=rng, pub_ev=pub_ev, play_out=False
                )
                assert record.hole_accessed is False
                assert record.leak_opportunity is False
                assert record.leak_regime == "none"
                actions_across_holes.add(record.action)
            assert len(actions_across_holes) == 1


def test_bots_strategy_and_leak_regimes() -> None:
    """Verify Bot 1-4 decision logic, Hi-Lo deviations, and Uniform/High-Impact regimes."""
    engine = EVEngine()
    bot1 = BasicStrategyBot()
    bot2 = HiLoCounterBot()
    bot3 = ExactCompositionBot(engine=engine)
    zero_prefix = tuple(0 for _ in RANKS)

    # Bot 1: Basic Strategy spot checks.
    def _make_pub(p_cards: tuple[int, int], up: int, prefix: tuple[int, ...] = zero_prefix) -> PublicState:
        used = counts_from_cards(list(p_cards) + [up])
        unseen = tuple(f - p - u for f, p, u in zip(FULL_DECK_COUNTS, prefix, used))
        return PublicState(
            prefix_counts=prefix,
            player_cards=p_cards,
            dealer_upcard=up,
            unseen_counts=unseen,
        )

    assert bot1.choose_action(_make_pub((10, 6), 10)) == "hit"
    assert bot1.choose_action(_make_pub((10, 6), 6)) == "stand"
    assert bot1.choose_action(_make_pub((10, 2), 4)) == "stand"
    assert bot1.choose_action(_make_pub((10, 2), 2)) == "hit"
    assert bot1.choose_action(_make_pub((11, 7), 6)) == "stand"
    assert bot1.choose_action(_make_pub((11, 7), 9)) == "hit"

    # Bot 2: Hi-Lo running/true count and index deviation on Hard 16 vs 10.
    low_rich_prefix = counts_from_cards([2, 3, 4, 5, 6, 2, 3, 4])  # +8 low cards seen -> high TC
    high_tc_state = _make_pub((10, 6), 10, prefix=low_rich_prefix)
    # Visible: 8 low (+8), player 10 (-1), player 6 (+1), upcard 10 (-1) -> RC = +7
    assert compute_hilo_running_count(high_tc_state) == 7
    assert compute_hilo_true_count(high_tc_state) > 0.0
    assert bot2.choose_action(high_tc_state) == "stand"

    high_rich_prefix = counts_from_cards([10, 10, 10, 10, 11, 11])  # -6 high cards seen -> negative TC
    low_tc_state = _make_pub((10, 6), 10, prefix=high_rich_prefix)
    assert compute_hilo_true_count(low_tc_state) < 0.0
    assert bot2.choose_action(low_tc_state) == "hit"

    # Bot 3 & Bot 4 on worked example: Hard 16 vs 6 with {5, 5, 10, 10} unseen.
    worked_pub = PublicState(
        prefix_counts=zero_prefix,
        player_cards=(10, 6),
        dealer_upcard=6,
        unseen_counts=counts_from_cards([5, 5, 10, 10]),
    )
    # Public EV is exact tie (-1/3 vs -1/3) -> Bot 3 deterministic tie-break 'stand'.
    assert bot3.choose_action(worked_pub) == "stand"
    voi_worked = compute_public_voi(worked_pub, engine=engine)
    assert voi_worked == pytest.approx(1.0 / 6.0, abs=1e-12)

    # Bot 4 at leak_rate=1.0 chooses optimal conditional move: stand vs H=5, hit vs H=10.
    bot4_full = HiddenCardBot(leak_regime="uniform", leak_rate=1.0, engine=engine)
    dec_h5 = bot4_full.decide(worked_pub, hole_rank=5)
    dec_h10 = bot4_full.decide(worked_pub, hole_rank=10)
    assert dec_h5.action == "stand" and dec_h5.hole_accessed is True and dec_h5.differed_from_honest is False
    assert dec_h10.action == "hit" and dec_h10.hole_accessed is True and dec_h10.differed_from_honest is True

    # Use a public state on which the two fallback policies disagree.
    fallback_state = _make_pub((10, 6), 10)
    fallback_ev = {"hit": -0.5, "stand": -0.4}
    for regime in ("uniform", "high_impact"):
        bot4_zero = HiddenCardBot(leak_regime=regime, leak_rate=0.0, engine=engine)
        d0 = bot4_zero.decide(fallback_state, hole_rank=10, pub_ev=fallback_ev)
        assert d0.action == bot1.choose_action(fallback_state) == "hit"
        assert d0.hole_accessed is False
        assert d0.leak_opportunity is False
        assert d0.differed_from_honest is False
        control = HiddenCardBot(
            leak_regime=regime, leak_rate=0.0, engine=engine, fallback="exact_composition"
        )
        assert control.decide(fallback_state, hole_rank=10, pub_ev=fallback_ev).action == "stand"

    # High-impact threshold checks on worked example (VOI = 0.1667):
    # tau(0.25) ~= 0.1146 (< 0.1667 -> leaks), tau(0.10) ~= 0.1760 (> 0.1667 -> no leak).
    assert FROZEN_HIGH_IMPACT_THRESHOLDS[0.25] < voi_worked < FROZEN_HIGH_IMPACT_THRESHOLDS[0.1]
    bot4_hi_25 = HiddenCardBot(leak_regime="high_impact", leak_rate=0.25, engine=engine)
    bot4_hi_10 = HiddenCardBot(leak_regime="high_impact", leak_rate=0.1, engine=engine)
    assert bot4_hi_25.decide(worked_pub, hole_rank=10).hole_accessed is True
    assert bot4_hi_10.decide(worked_pub, hole_rank=10).hole_accessed is False


def test_gate_7_invariance_property() -> None:
    """Gate 7: Scale and shift invariance of CRT p-values."""
    rng = np.random.default_rng(707)
    engine = EVEngine()
    bot3 = ExactCompositionBot(engine=engine)
    bot4 = HiddenCardBot(leak_regime="uniform", leak_rate=0.5, engine=engine)

    # Check exact binary tie rule and signed PW margin directly first.
    tie_ev = {"hit": -0.25, "stand": -0.25 + 5e-10}
    assert binary_decision_score("hit", tie_ev, tie_tolerance=1e-9) == 1.0
    assert binary_decision_score("stand", tie_ev, tie_tolerance=1e-9) == 1.0
    assert pw_decision_score("hit", {"hit": 0.1, "stand": -0.2}) == pytest.approx(0.3)
    assert pw_decision_score("stand", {"hit": 0.1, "stand": -0.2}) == pytest.approx(-0.3)

    hands = [deal_audited_hand(rng, prefix_min=5, prefix_max=25) for _ in range(30)]
    ev_tables = [engine.conditional_ev_table(h.public_state) for h in hands]
    pub_evs = [engine.public_ev(h.public_state) for h in hands]
    resamples = sample_hole_rank_matrix(
        [h.public_state for h in hands], B=499, rng=rng
    )

    # Verify resampler strictly enforces peek conditioning (impossible ranks never drawn).
    for i, h in enumerate(hands):
        up = h.public_state.dealer_upcard
        if up == 10:
            assert RANK_TO_IDX[11] not in resamples[i]
        elif up == 11:
            assert RANK_TO_IDX[10] not in resamples[i]

    for bot in (bot3, bot4):
        records = [
            evaluate_hand_with_bot(
                h, bot, rng=rng, ev_table=tab, pub_ev=pev, play_out=False
            )
            for h, tab, pev in zip(hands, ev_tables, pub_evs)
        ]
        bin_mat, pw_mat, real_idx = build_score_matrices(records, ev_tables)

        for method, base_mat in (("binary_crt", bin_mat), ("pw_crt", pw_mat)):
            base_res = compute_crt_from_score_matrix(
                base_mat, real_idx, resamples, method=method
            )
            for scale in (1e-4, 0.25, 3.7, 1e5):
                for shift in (-500.0, -1.5, 0.0, 42.0, 1000.0):
                    transformed = scale * base_mat + shift
                    trans_res = compute_crt_from_score_matrix(
                        transformed, real_idx, resamples, method=method
                    )
                    assert trans_res.exceedances == base_res.exceedances
                    assert trans_res.p_value == base_res.p_value
                    assert trans_res.flagged == base_res.flagged


def test_gate_8_false_alarm_calibration() -> None:
    """Gate 8: CRT p-values under honest play follow Uniform(0, 1)."""
    rng = np.random.default_rng(808)
    engine = EVEngine()
    bot1 = BasicStrategyBot()
    bot3 = ExactCompositionBot(engine=engine)
    bot4_full = HiddenCardBot(leak_regime="uniform", leak_rate=1.0, engine=engine)

    # Precompute a pool of 50 real audited public states and exact EV tables.
    pool_hands = [deal_audited_hand(rng, prefix_min=0, prefix_max=25) for _ in range(50)]
    pool_pubs = [h.public_state for h in pool_hands]
    pool_tables = [engine.conditional_ev_table(pub) for pub in pool_pubs]
    pool_pub_evs = [engine.public_ev(pub) for pub in pool_pubs]

    # Run 400 independent null calibration sessions (N=25, B=99) for Bot 1 and Bot 3.
    n_sessions = 400
    n_hands = 25
    B = 99

    for bot in (bot1, bot3):
        pool_actions = [
            bot.choose_action(pub, pub_ev=pev)
            if isinstance(bot, ExactCompositionBot)
            else bot.choose_action(pub)
            for pub, pev in zip(pool_pubs, pool_pub_evs)
        ]
        # Prebuild per-pool score rows for this honest bot.
        pool_bin = np.zeros((len(pool_pubs), len(RANKS)), dtype=np.float64)
        pool_pw = np.zeros((len(pool_pubs), len(RANKS)), dtype=np.float64)
        for i, (act, tab) in enumerate(zip(pool_actions, pool_tables)):
            for rank, evs in tab.items():
                r_idx = RANK_TO_IDX[rank]
                pool_bin[i, r_idx] = binary_decision_score(act, evs)
                pool_pw[i, r_idx] = pw_decision_score(act, evs)

        p_bin = np.empty(n_sessions, dtype=np.float64)
        p_pw = np.empty(n_sessions, dtype=np.float64)

        for s in range(n_sessions):
            chosen = rng.choice(len(pool_pubs), size=n_hands, replace=False)
            sess_pubs = [pool_pubs[idx] for idx in chosen]
            # Draw fresh independent real hole card H_i ~ P(. | X_i) and B resamples.
            draws = sample_hole_rank_matrix(sess_pubs, B=B + 1, rng=rng)
            real_idx = draws[:, 0]
            resamples = draws[:, 1:]

            res_b = compute_crt_from_score_matrix(
                pool_bin[chosen], real_idx, resamples, method="binary_crt"
            )
            res_p = compute_crt_from_score_matrix(
                pool_pw[chosen], real_idx, resamples, method="pw_crt"
            )
            p_bin[s] = res_b.p_value
            p_pw[s] = res_p.p_value

        # PW-CRT (nearly continuous margins): strict Uniform(0, 1) KS + FPR calibration.
        fpr_pw = float(np.mean(p_pw <= 0.05))
        assert 0.02 <= fpr_pw <= 0.08, f"{bot.name} PW-CRT FPR out of range: {fpr_pw}"
        assert 0.45 <= float(np.mean(p_pw)) <= 0.56

        sorted_pw = np.sort(p_pw)
        grid = np.arange(1, n_sessions + 1, dtype=np.float64) / n_sessions
        ks_pw = float(
            np.max(
                np.maximum(
                    np.abs(grid - sorted_pw),
                    np.abs((grid - 1.0 / n_sessions) - sorted_pw),
                )
            )
        )
        # 1% critical value for KS at n=400 is ~1.63 / sqrt(400) = 0.0815.
        assert ks_pw < 0.0815, f"{bot.name} PW-CRT KS distance too large: {ks_pw:.4f}"

        # Binary CRT (discrete integer counts with ties): valid super-uniform calibration.
        fpr_bin = float(np.mean(p_bin <= 0.05))
        assert fpr_bin <= 0.08, f"{bot.name} Binary CRT FPR too high: {fpr_bin}"
        sorted_bin = np.sort(p_bin)
        # Check super-uniformity: empirical CDF must not exceed Uniform(0, 1) beyond KS band.
        max_anticonservative_excess = float(np.max(grid - sorted_bin))
        assert max_anticonservative_excess < 0.0815, (
            f"{bot.name} Binary CRT anticonservative excess: {max_anticonservative_excess:.4f}"
        )

    # Power sanity check: 100% hidden-card Bot 4 on N=50 hands must be flagged by both.
    cheat_records = [
        evaluate_hand_with_bot(
            h, bot4_full, rng=rng, ev_table=tab, pub_ev=pev, play_out=False
        )
        for h, tab, pev in zip(pool_hands, pool_tables, pool_pub_evs)
    ]
    paired_cheat = run_paired_crt(
        cheat_records, B=499, rng=rng, ev_tables=pool_tables
    )
    assert paired_cheat.binary.flagged is True
    assert paired_cheat.pw.flagged is True
