"""Exact Expected Value (EV) engine for Blackjack PW-CRT.

Computes:
- Conditional EV Q(a | X, H) for a given public state X, dealer hole rank H, and action a.
- Public EV as the exact probability-weighted average over legal peek-conditioned
  remaining hole ranks.
- State caching for exact EV lookups and dynamic verification.
"""

from __future__ import annotations

from typing import Sequence

from src.simulator import (
    RANK_TO_IDX,
    RANKS,
    VALID_ACTIONS,
    PublicState,
    evaluate_hand,
    get_peek_conditioned_probs,
    settle_hand,
)

# Dealer final outcome probabilities: (p_17, p_18, p_19, p_20, p_21, p_bust).
DealerProbs = tuple[float, float, float, float, float, float]
_DEALER_TERMINAL = (
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
)


def _add_card_state(total: int, is_soft: bool, card_rank: int) -> tuple[int, bool]:
    """Update (total, is_soft) when adding a single card rank."""
    aces = 1 if is_soft else 0
    new_total = total + card_rank
    if card_rank == 11:
        aces += 1
    while new_total > 21 and aces > 0:
        new_total -= 10
        aces -= 1
    return new_total, aces > 0


def _decrement_count(counts: tuple[int, ...], idx: int) -> tuple[int, ...]:
    """Return a new count tuple with counts[idx] decremented by 1."""
    lst = list(counts)
    lst[idx] -= 1
    return tuple(lst)


def _ev_against_dealer_probs(player_total: int, dealer_probs: DealerProbs) -> float:
    """Compute exact expected payoff for a standing player_total <= 21."""
    ev = dealer_probs[5] * 1.0  # dealer bust -> +1
    for i, dealer_total in enumerate((17, 18, 19, 20, 21)):
        p = dealer_probs[i]
        if p > 0.0:
            ev += p * settle_hand(player_total, dealer_total)
    return ev


class EVEngine:
    """Exact Blackjack EV calculator with multiset DP memoization and table caching."""

    def __init__(self, continuation_hit_below: int = 17) -> None:
        self.continuation_hit_below = continuation_hit_below
        self._dealer_memo: dict[tuple[int, bool, tuple[int, ...]], DealerProbs] = {}
        self._player_hit_memo: dict[
            tuple[int, bool, int, bool, tuple[int, ...], bool], float
        ] = {}
        self._cond_table_cache: dict[
            tuple[tuple[int, int], int, tuple[int, ...]],
            dict[int, dict[str, float]],
        ] = {}
        self._public_ev_cache: dict[
            tuple[tuple[int, int], int, tuple[int, ...]],
            dict[str, float],
        ] = {}

    def clear_cache(self) -> None:
        """Clear all memoization and EV lookup caches."""
        self._dealer_memo.clear()
        self._player_hit_memo.clear()
        self._cond_table_cache.clear()
        self._public_ev_cache.clear()

    def _dealer_outcome_probs(
        self,
        dealer_total: int,
        dealer_soft: bool,
        remaining_counts: tuple[int, ...],
        use_cache: bool,
    ) -> DealerProbs:
        """Compute exact S17 dealer outcome distribution from remaining_counts."""
        if dealer_total >= 17:
            return _DEALER_TERMINAL[min(dealer_total - 17, 5)]

        key = (dealer_total, dealer_soft, remaining_counts)
        if use_cache:
            cached = self._dealer_memo.get(key)
            if cached is not None:
                return cached

        total_cards = sum(remaining_counts)
        if total_cards <= 0:
            raise ValueError("Deck exhausted before dealer reached 17.")

        acc = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for idx, count in enumerate(remaining_counts):
            if count == 0:
                continue
            p = count / total_cards
            next_total, next_soft = _add_card_state(
                dealer_total, dealer_soft, RANKS[idx]
            )
            # A terminal draw contributes only to one bucket and never uses the
            # remaining deck, so there is no need to copy its counts or recurse.
            if next_total >= 17:
                acc[min(next_total - 17, 5)] += p
                continue
            sub = self._dealer_outcome_probs(
                next_total, next_soft, _decrement_count(remaining_counts, idx),
                use_cache=use_cache,
            )
            for j in range(6):
                acc[j] += p * sub[j]

        result: DealerProbs = tuple(acc)  # type: ignore[assignment]
        if use_cache:
            self._dealer_memo[key] = result
        return result

    def _player_hit_ev(
        self,
        player_total: int,
        player_soft: bool,
        dealer_total: int,
        dealer_soft: bool,
        remaining_counts: tuple[int, ...],
        must_hit: bool,
        use_cache: bool,
    ) -> float:
        """Compute exact EV when player hits (initially must_hit=True, then < 17)."""
        if player_total > 21:
            return -1.0
        if not must_hit and player_total >= self.continuation_hit_below:
            dealer_probs = self._dealer_outcome_probs(
                dealer_total, dealer_soft, remaining_counts, use_cache=use_cache
            )
            return _ev_against_dealer_probs(player_total, dealer_probs)

        key = (
            player_total,
            player_soft,
            dealer_total,
            dealer_soft,
            remaining_counts,
            must_hit,
        )
        if use_cache and key in self._player_hit_memo:
            return self._player_hit_memo[key]

        total_cards = sum(remaining_counts)
        if total_cards <= 0:
            raise ValueError("Deck exhausted during player hit continuation.")

        ev = 0.0
        for idx, count in enumerate(remaining_counts):
            if count == 0:
                continue
            p = count / total_cards
            next_total, next_soft = _add_card_state(
                player_total, player_soft, RANKS[idx]
            )
            next_counts = _decrement_count(remaining_counts, idx)
            ev += p * self._player_hit_ev(
                next_total,
                next_soft,
                dealer_total,
                dealer_soft,
                next_counts,
                must_hit=False,
                use_cache=use_cache,
            )

        if use_cache:
            self._player_hit_memo[key] = ev
        return ev

    def conditional_ev(
        self,
        public_state: PublicState,
        hole_rank: int,
        action: str,
        use_cache: bool = True,
    ) -> float:
        """Compute exact conditional EV Q(a | X, H) for action in {'hit', 'stand'}."""
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action {action!r}; expected {VALID_ACTIONS}.")
        if use_cache:
            table = self.conditional_ev_table(public_state, use_cache=True)
            if hole_rank not in table:
                raise ValueError(
                    f"Hole rank {hole_rank} is illegal or unavailable in public_state."
                )
            return table[hole_rank][action]

        return self._compute_conditional_ev_direct(
            public_state, hole_rank, action, use_cache=False
        )

    def _compute_conditional_ev_direct(
        self,
        public_state: PublicState,
        hole_rank: int,
        action: str,
        use_cache: bool,
    ) -> float:
        """Directly compute Q(a | X, H) without consulting the outer table cache."""
        hole_idx = RANK_TO_IDX[hole_rank]
        if public_state.unseen_counts[hole_idx] <= 0:
            raise ValueError(f"Hole rank {hole_rank} has zero unseen count.")
        if (public_state.dealer_upcard == 10 and hole_rank == 11) or (
            public_state.dealer_upcard == 11 and hole_rank == 10
        ):
            raise ValueError(
                f"Hole rank {hole_rank} is impossible under dealer peek for upcard "
                f"{public_state.dealer_upcard}."
            )

        remaining_counts = _decrement_count(public_state.unseen_counts, hole_idx)
        player_total, player_soft = evaluate_hand(public_state.player_cards)
        dealer_total, dealer_soft = evaluate_hand(
            (public_state.dealer_upcard, hole_rank)
        )

        if action == "stand":
            dealer_probs = self._dealer_outcome_probs(
                dealer_total, dealer_soft, remaining_counts, use_cache=use_cache
            )
            return _ev_against_dealer_probs(player_total, dealer_probs)

        return self._player_hit_ev(
            player_total,
            player_soft,
            dealer_total,
            dealer_soft,
            remaining_counts,
            must_hit=True,
            use_cache=use_cache,
        )

    @staticmethod
    def _state_cache_key(
        public_state: PublicState,
    ) -> tuple[tuple[int, int], int, tuple[int, ...]]:
        """Build cache key from (sorted player_cards, dealer_upcard, unseen_counts)."""
        c1, c2 = public_state.player_cards
        sorted_cards = (c1, c2) if c1 <= c2 else (c2, c1)
        return (sorted_cards, public_state.dealer_upcard, public_state.unseen_counts)

    def conditional_ev_table(
        self, public_state: PublicState, use_cache: bool = True
    ) -> dict[int, dict[str, float]]:
        """Compute Q(a | X, H) for all peek-legal hole ranks H with unseen_count > 0."""
        cache_key = self._state_cache_key(public_state)
        if use_cache and cache_key in self._cond_table_cache:
            return self._cond_table_cache[cache_key]

        probs = get_peek_conditioned_probs(
            public_state.unseen_counts, public_state.dealer_upcard
        )
        table: dict[int, dict[str, float]] = {}
        for idx, rank in enumerate(RANKS):
            if probs[idx] <= 0.0:
                continue
            table[rank] = {
                "hit": self._compute_conditional_ev_direct(
                    public_state, rank, "hit", use_cache=use_cache
                ),
                "stand": self._compute_conditional_ev_direct(
                    public_state, rank, "stand", use_cache=use_cache
                ),
            }

        if use_cache:
            self._cond_table_cache[cache_key] = table
        return table

    def public_ev(
        self, public_state: PublicState, use_cache: bool = True
    ) -> dict[str, float]:
        """Compute peek-conditioned Public EV E[Q(a | X, H) | X] for hit and stand."""
        cache_key = self._state_cache_key(public_state)
        if use_cache and cache_key in self._public_ev_cache:
            return self._public_ev_cache[cache_key]

        probs = get_peek_conditioned_probs(
            public_state.unseen_counts, public_state.dealer_upcard
        )
        table = self.conditional_ev_table(public_state, use_cache=use_cache)

        ev_hit = 0.0
        ev_stand = 0.0
        for idx, rank in enumerate(RANKS):
            p = float(probs[idx])
            if p <= 0.0:
                continue
            ev_hit += p * table[rank]["hit"]
            ev_stand += p * table[rank]["stand"]

        result = {"hit": ev_hit, "stand": ev_stand}
        if use_cache:
            self._public_ev_cache[cache_key] = result
        return result


def compute_conditional_ev(
    public_state: PublicState,
    hole_rank: int,
    action: str,
    engine: EVEngine | None = None,
) -> float:
    """Functional wrapper for Q(a | X, H)."""
    ev_engine = engine if engine is not None else EVEngine()
    return ev_engine.conditional_ev(public_state, hole_rank, action)


def compute_public_ev(
    public_state: PublicState,
    engine: EVEngine | None = None,
) -> dict[str, float]:
    """Functional wrapper for peek-conditioned Public EV."""
    ev_engine = engine if engine is not None else EVEngine()
    return ev_engine.public_ev(public_state)
