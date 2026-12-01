"""Blackjack environment and hand simulator under frozen CS 215 specification rules.

Rules:
- Single 52-card deck freshly shuffled per audited decision.
- Random revealed prefix of 0-25 face-up cards dealt to the public discard tray before each hand.
- All dealer upcards (2-Ace) with American dealer-peek rules: natural blackjacks
  (player or dealer) end automatically and are excluded from the audit log.
- Initial decision is strictly Hit or Stand.
- Fixed continuation policy after initial Hit: Hit < 17, Stand >= 17.
- Dealer stands on all 17s (S17), with proper soft/hard Ace handling.
- Fixed 1-unit wager (win = +1, loss = -1, tie = 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# 10 Blackjack rank classes: 2-9 (4 each), 10/J/Q/K (16 total), Ace=11 (4 total).
RANKS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
RANK_TO_IDX: dict[int, int] = {rank: idx for idx, rank in enumerate(RANKS)}
FULL_DECK_COUNTS: tuple[int, ...] = (4, 4, 4, 4, 4, 4, 4, 4, 16, 4)
DECK_SIZE: int = 52
VALID_ACTIONS: tuple[str, str] = ("hit", "stand")


@dataclass(frozen=True)
class PublicState:
    """Publicly observable state X available to all bots and CRT resamplers."""

    prefix_counts: tuple[int, ...]
    player_cards: tuple[int, int]
    dealer_upcard: int
    unseen_counts: tuple[int, ...]


@dataclass(frozen=True)
class DealtHand:
    """Complete dealt hand state prior to player's initial decision."""

    public_state: PublicState
    dealer_hole: int
    remaining_counts: tuple[int, ...]


@dataclass(frozen=True)
class AuditRecord:
    """Logged audited decision record for CRT evaluation."""

    public_state: PublicState
    action: str
    hole_rank: int
    bot_type: str
    leak_regime: str
    leak_opportunity: bool
    hole_accessed: bool
    differed_from_honest: bool
    payoff: int


def counts_from_cards(cards: Sequence[int]) -> tuple[int, ...]:
    """Convert a sequence of card ranks into a 10-element count tuple."""
    counts = [0] * len(RANKS)
    for card in cards:
        counts[RANK_TO_IDX[card]] += 1
    return tuple(counts)


def subtract_counts(base: Sequence[int], used: Sequence[int]) -> tuple[int, ...]:
    """Subtract rank counts element-wise, validating non-negative remainders."""
    result = [b - u for b, u in zip(base, used)]
    if any(r < 0 for r in result):
        raise ValueError("Rank count underflow: used more cards than available.")
    return tuple(result)


def evaluate_hand(cards: Sequence[int]) -> tuple[int, bool]:
    """Evaluate a Blackjack hand with soft/hard Ace handling.

    Returns (total, is_soft) where is_soft is True if an Ace still counts as 11.
    """
    total = sum(cards)
    aces = sum(1 for c in cards if c == 11)
    while total > 21 and aces > 0:
        total -= 10
        aces -= 1
    return total, aces > 0


def is_natural_blackjack(cards: Sequence[int]) -> bool:
    """Return True if a 2-card hand totals 21."""
    return len(cards) == 2 and evaluate_hand(cards)[0] == 21


def get_peek_conditioned_probs(
    unseen_counts: Sequence[int], dealer_upcard: int
) -> np.ndarray:
    """Compute P(H = r | X) over RANKS with American dealer-peek conditioning.

    Against a dealer 10 upcard, Ace (11) is impossible.
    Against a dealer Ace (11) upcard, 10-value (10) is impossible.
    """
    weights = np.array(unseen_counts, dtype=np.float64)
    if dealer_upcard == 10:
        weights[RANK_TO_IDX[11]] = 0.0
    elif dealer_upcard == 11:
        weights[RANK_TO_IDX[10]] = 0.0

    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError("No legal hole ranks remain after peek conditioning.")
    return weights / total


def sample_card_from_counts(
    counts: list[int], rng: np.random.Generator
) -> int:
    """Draw one card rank without replacement from a mutable rank-count list."""
    total = sum(counts)
    if total <= 0:
        raise ValueError("Cannot draw from an empty deck.")
    probs = np.array(counts, dtype=np.float64) / total
    idx = int(rng.choice(len(RANKS), p=probs))
    counts[idx] -= 1
    return RANKS[idx]


def deal_single_hand(
    rng: np.random.Generator,
    prefix_min: int = 0,
    prefix_max: int = 25,
) -> DealtHand:
    """Deal a fresh 52-card hand with a random 0-25 card revealed prefix."""
    deck = list(FULL_DECK_COUNTS)
    prefix_len = int(rng.integers(prefix_min, prefix_max + 1))

    prefix_cards = [sample_card_from_counts(deck, rng) for _ in range(prefix_len)]
    prefix_counts = counts_from_cards(prefix_cards)

    player_cards = (
        sample_card_from_counts(deck, rng),
        sample_card_from_counts(deck, rng),
    )
    dealer_upcard = sample_card_from_counts(deck, rng)
    dealer_hole = sample_card_from_counts(deck, rng)

    # Unseen counts from the player's perspective include dealer_hole + remaining deck.
    unseen_counts = list(deck)
    unseen_counts[RANK_TO_IDX[dealer_hole]] += 1

    public_state = PublicState(
        prefix_counts=prefix_counts,
        player_cards=player_cards,
        dealer_upcard=dealer_upcard,
        unseen_counts=tuple(unseen_counts),
    )
    return DealtHand(
        public_state=public_state,
        dealer_hole=dealer_hole,
        remaining_counts=tuple(deck),
    )


def is_eligible_audited_hand(dealt: DealtHand) -> bool:
    """Return True if neither player nor dealer has a natural blackjack."""
    player_natural = is_natural_blackjack(dealt.public_state.player_cards)
    dealer_natural = is_natural_blackjack(
        (dealt.public_state.dealer_upcard, dealt.dealer_hole)
    )
    return not (player_natural or dealer_natural)


def deal_audited_hand(
    rng: np.random.Generator,
    prefix_min: int = 0,
    prefix_max: int = 25,
) -> DealtHand:
    """Deal fresh hands until an eligible (non-natural) audited hand is obtained."""
    while True:
        dealt = deal_single_hand(rng, prefix_min=prefix_min, prefix_max=prefix_max)
        if is_eligible_audited_hand(dealt):
            return dealt


def settle_hand(player_total: int, dealer_total: int) -> int:
    """Settle a completed hand under fixed 1-unit stakes (+1, 0, -1)."""
    if player_total > 21:
        return -1
    if dealer_total > 21:
        return 1
    if player_total > dealer_total:
        return 1
    if player_total < dealer_total:
        return -1
    return 0


def play_hand(
    dealt: DealtHand,
    action: str,
    rng: np.random.Generator,
    continuation_hit_below: int = 17,
) -> int:
    """Play out an eligible hand from the initial decision and return payoff."""
    if action not in VALID_ACTIONS:
        raise ValueError(f"Invalid action {action!r}; expected one of {VALID_ACTIONS}.")

    deck = list(dealt.remaining_counts)
    player_cards = list(dealt.public_state.player_cards)

    if action == "hit":
        player_cards.append(sample_card_from_counts(deck, rng))
        while evaluate_hand(player_cards)[0] < continuation_hit_below:
            player_cards.append(sample_card_from_counts(deck, rng))

    player_total, _ = evaluate_hand(player_cards)
    if player_total > 21:
        return -1

    dealer_cards = [dealt.public_state.dealer_upcard, dealt.dealer_hole]
    while evaluate_hand(dealer_cards)[0] < 17:
        dealer_cards.append(sample_card_from_counts(deck, rng))

    dealer_total, _ = evaluate_hand(dealer_cards)
    return settle_hand(player_total, dealer_total)
