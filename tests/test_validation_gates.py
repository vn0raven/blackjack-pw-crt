"""Test harness and pre-benchmark validation gate stubs for Blackjack PW-CRT."""

import importlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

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


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_6_information_isolation() -> None:
    """Gate 6: Bots 1-3 cannot read dealer hole rank H."""


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_7_invariance_property() -> None:
    """Gate 7: Scale and shift invariance of CRT p-values."""


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_8_false_alarm_calibration() -> None:
    """Gate 8: CRT p-values under honest play follow Uniform(0, 1)."""
