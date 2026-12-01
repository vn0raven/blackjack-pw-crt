"""4-bot decision hierarchy and leak regimes for Blackjack PW-CRT.

Bots:
- Bot 1: Basic Strategy (no hole-card access).
- Bot 2: Hi-Lo Card Counter (no hole-card access).
- Bot 3: Exact Composition Counter (public EV maximization; no hole-card access).
- Bot 4: Hidden-Card Bot supporting Uniform leak rates and High-Impact Targeted
  leak regimes using a frozen dev-set threshold.

Strict information isolation ensures Bots 1-3 cannot read the dealer hole rank H.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from src.ev_engine import EVEngine
from src.simulator import (
    DECK_SIZE,
    RANKS,
    AuditRecord,
    DealtHand,
    PublicState,
    deal_audited_hand,
    evaluate_hand,
    get_peek_conditioned_probs,
    play_hand,
)

TIE_TOLERANCE: float = 1e-9

# Dedicated development seed & sample size disjoint from pilot and final benchmarks.
HIGH_IMPACT_DEV_SEED: int = 20260601
HIGH_IMPACT_DEV_HANDS: int = 2000

# Frozen dev-set quantile thresholds tau(r) = quantile(VOI(X), 1 - r) calibrated
# on HIGH_IMPACT_DEV_HANDS = 2000 audited hands with seed HIGH_IMPACT_DEV_SEED.
FROZEN_HIGH_IMPACT_THRESHOLDS: dict[float, float] = {
    0.0: float("inf"),
    0.1: 0.175997498740,
    0.25: 0.114643694843,
    0.5: 0.030514931276,
    1.0: float("-inf"),
}

VALID_LEAK_REGIMES: tuple[str, str] = ("uniform", "high_impact")

# Hi-Lo card tags indexed alongside RANKS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11).
_HILO_TAGS: tuple[int, ...] = (1, 1, 1, 1, 1, 0, 0, 0, -1, -1)
_RANK_TO_HILO: dict[int, int] = dict(zip(RANKS, _HILO_TAGS))


@dataclass(frozen=True)
class BotDecision:
    """Detailed decision output for Bot 4 (Hidden-Card Bot)."""

    action: str
    honest_action: str
    leak_opportunity: bool
    hole_accessed: bool
    differed_from_honest: bool
    public_voi: float | None = None


def compute_hilo_running_count(public_state: PublicState) -> int:
    """Compute Hi-Lo running count across all publicly visible cards.

    Tags: 2-6 -> +1, 7-9 -> 0, 10 and Ace (11) -> -1.
    Includes revealed prefix cards, player's initial two cards, and dealer upcard.
    """
    rc = sum(
        count * tag
        for count, tag in zip(public_state.prefix_counts, _HILO_TAGS)
    )
    rc += _RANK_TO_HILO[public_state.player_cards[0]]
    rc += _RANK_TO_HILO[public_state.player_cards[1]]
    rc += _RANK_TO_HILO[public_state.dealer_upcard]
    return rc


def compute_hilo_true_count(public_state: PublicState) -> float:
    """Compute Hi-Lo true count = running_count / remaining_decks.

    Uses total unseen cards (which includes the hidden hole card) as a pure
    function of public state X.
    """
    unseen_total = sum(public_state.unseen_counts)
    if unseen_total <= 0:
        raise ValueError("PublicState unseen_counts cannot sum to zero.")
    remaining_decks = unseen_total / float(DECK_SIZE)
    return compute_hilo_running_count(public_state) / remaining_decks


def compute_public_voi(
    public_state: PublicState,
    engine: EVEngine | None = None,
    ev_table: Mapping[int, Mapping[str, float]] | None = None,
    pub_ev: Mapping[str, float] | None = None,
) -> float:
    """Compute pre-action public Value of Information VOI(X) >= 0.

    VOI(X) = E_{H ~ P(. | X)}[max_a Q(a | X, H)] - max_a E_{H ~ P(. | X)}[Q(a | X, H)].
    Depends strictly on PublicState X (never on actual hole rank H).
    """
    ev_eng = engine if engine is not None else EVEngine()
    table = (
        ev_table
        if ev_table is not None
        else ev_eng.conditional_ev_table(public_state)
    )
    probs = get_peek_conditioned_probs(
        public_state.unseen_counts, public_state.dealer_upcard
    )

    if pub_ev is None:
        ev_hit = 0.0
        ev_stand = 0.0
        for idx, rank in enumerate(RANKS):
            p = float(probs[idx])
            if p <= 0.0:
                continue
            ev_hit += p * table[rank]["hit"]
            ev_stand += p * table[rank]["stand"]
        best_pub = max(ev_hit, ev_stand)
    else:
        best_pub = max(pub_ev["hit"], pub_ev["stand"])

    exp_best = 0.0
    for idx, rank in enumerate(RANKS):
        p = float(probs[idx])
        if p <= 0.0:
            continue
        exp_best += p * max(table[rank]["hit"], table[rank]["stand"])

    return max(0.0, exp_best - best_pub)


def calibrate_high_impact_thresholds(
    leak_rates: Sequence[float] = (0.1, 0.25, 0.5),
    n_hands: int = HIGH_IMPACT_DEV_HANDS,
    seed: int = HIGH_IMPACT_DEV_SEED,
    engine: EVEngine | None = None,
) -> dict[float, float]:
    """Calibrate High-Impact Targeted VOI(X) quantile thresholds on a dev seed."""
    rng = np.random.default_rng(seed)
    ev_eng = engine if engine is not None else EVEngine()
    vois = np.empty(n_hands, dtype=np.float64)

    for i in range(n_hands):
        dealt = deal_audited_hand(rng)
        pub = dealt.public_state
        tab = ev_eng.conditional_ev_table(pub)
        pub_ev = ev_eng.public_ev(pub)
        vois[i] = compute_public_voi(pub, engine=ev_eng, ev_table=tab, pub_ev=pub_ev)

    thresholds: dict[float, float] = {0.0: float("inf"), 1.0: float("-inf")}
    for rate in leak_rates:
        if rate == 0.0:
            thresholds[0.0] = float("inf")
        elif rate == 1.0:
            thresholds[1.0] = float("-inf")
        elif 0.0 < rate < 1.0:
            thresholds[float(rate)] = float(np.quantile(vois, 1.0 - rate))
        else:
            raise ValueError(f"Leak rate must be in [0, 1]; got {rate}.")
    return thresholds


class HonestBot(ABC):
    """Base interface for honest bots (Bots 1-3) strictly isolated from hole rank H."""

    name: str

    @abstractmethod
    def choose_action(self, public_state: PublicState) -> str:
        """Choose 'hit' or 'stand' using strictly public information X."""


class BasicStrategyBot(HonestBot):
    """Bot 1: Standard Hit/Stand single-deck S17 Basic Strategy lookup table."""

    name: str = "basic_strategy"

    def choose_action(self, public_state: PublicState) -> str:
        total, is_soft = evaluate_hand(public_state.player_cards)
        up = public_state.dealer_upcard

        if is_soft:
            if total <= 17:
                return "hit"
            if total == 18:
                return "stand" if 2 <= up <= 8 else "hit"
            return "stand"

        if total <= 11:
            return "hit"
        if total == 12:
            return "stand" if 4 <= up <= 6 else "hit"
        if 13 <= total <= 16:
            return "stand" if 2 <= up <= 6 else "hit"
        return "stand"


class HiLoCounterBot(HonestBot):
    """Bot 2: Hi-Lo card counter applying Illustrious-18 Hit/Stand deviations."""

    name: str = "hilo_counter"

    def __init__(self) -> None:
        self._basic = BasicStrategyBot()

    def choose_action(self, public_state: PublicState) -> str:
        total, is_soft = evaluate_hand(public_state.player_cards)
        up = public_state.dealer_upcard

        if not is_soft:
            tc = compute_hilo_true_count(public_state)
            if total == 16 and up == 10:
                return "stand" if tc >= 0.0 else "hit"
            if total == 15 and up == 10:
                return "stand" if tc >= 4.0 else "hit"
            if total == 16 and up == 9:
                return "stand" if tc >= 5.0 else "hit"
            if total == 12 and up == 3:
                return "stand" if tc >= 2.0 else "hit"
            if total == 12 and up == 2:
                return "stand" if tc >= 3.0 else "hit"
            if total == 12 and up == 4:
                return "hit" if tc < 0.0 else "stand"
            if total == 12 and up == 5:
                return "hit" if tc < -2.0 else "stand"
            if total == 12 and up == 6:
                return "hit" if tc < -1.0 else "stand"
            if total == 13 and up == 2:
                return "hit" if tc < -1.0 else "stand"
            if total == 13 and up == 3:
                return "hit" if tc < -2.0 else "stand"

        return self._basic.choose_action(public_state)


class ExactCompositionBot(HonestBot):
    """Bot 3: Mathematically optimal honest player maximizing peek-conditioned Public EV."""

    name: str = "exact_composition"

    def __init__(self, engine: EVEngine | None = None) -> None:
        self.engine = engine if engine is not None else EVEngine()

    def choose_action(
        self,
        public_state: PublicState,
        pub_ev: Mapping[str, float] | None = None,
    ) -> str:
        """Select action maximizing Public EV E[Q(a | X, H) | X]."""
        evs = pub_ev if pub_ev is not None else self.engine.public_ev(public_state)
        if abs(evs["hit"] - evs["stand"]) <= TIE_TOLERANCE:
            return "stand"
        return "hit" if evs["hit"] > evs["stand"] else "stand"


class HiddenCardBot:
    """Bot 4: Hidden-Card Bot supporting Uniform and High-Impact Targeted leak regimes."""

    name: str = "hidden_card"

    def __init__(
        self,
        leak_regime: str = "uniform",
        leak_rate: float = 1.0,
        engine: EVEngine | None = None,
        high_impact_thresholds: Mapping[float, float] | None = None,
        fallback: str = "basic_strategy",
    ) -> None:
        if leak_regime not in VALID_LEAK_REGIMES:
            raise ValueError(
                f"Invalid leak_regime {leak_regime!r}; expected one of {VALID_LEAK_REGIMES}."
            )
        if not (0.0 <= leak_rate <= 1.0):
            raise ValueError(f"leak_rate must be in [0.0, 1.0]; got {leak_rate}.")

        self.leak_regime = leak_regime
        self.leak_rate = float(leak_rate)
        self.engine = engine if engine is not None else EVEngine()
        if fallback == "basic_strategy":
            self._honest_fallback = BasicStrategyBot()
        elif fallback == "exact_composition":
            self._honest_fallback = ExactCompositionBot(engine=self.engine)
        else:
            raise ValueError(f"Unsupported hidden-card fallback: {fallback!r}")
        self.high_impact_thresholds: dict[float, float] = (
            dict(high_impact_thresholds)
            if high_impact_thresholds is not None
            else dict(FROZEN_HIGH_IMPACT_THRESHOLDS)
        )

        if (
            self.leak_regime == "high_impact"
            and 0.0 < self.leak_rate < 1.0
            and self.leak_rate not in self.high_impact_thresholds
        ):
            raise ValueError(
                f"Missing frozen high-impact threshold for leak_rate={self.leak_rate}. "
                f"Available keys: {sorted(self.high_impact_thresholds.keys())}."
            )

    def decide(
        self,
        public_state: PublicState,
        hole_rank: int,
        rng: np.random.Generator | None = None,
        ev_table: Mapping[int, Mapping[str, float]] | None = None,
        pub_ev: Mapping[str, float] | None = None,
    ) -> BotDecision:
        """Use the hole rank on leak hands and the configured public policy otherwise."""
        if isinstance(self._honest_fallback, ExactCompositionBot):
            honest_action = self._honest_fallback.choose_action(public_state, pub_ev=pub_ev)
        else:
            honest_action = self._honest_fallback.choose_action(public_state)

        public_voi: float | None = None
        if self.leak_rate == 0.0:
            leak_opportunity = False
        elif self.leak_rate == 1.0:
            leak_opportunity = True
        elif self.leak_regime == "uniform":
            if rng is None:
                raise ValueError("Uniform leak regime requires an rng when 0 < leak_rate < 1.")
            leak_opportunity = bool(rng.random() < self.leak_rate)
        else:
            public_voi = compute_public_voi(
                public_state,
                engine=self.engine,
                ev_table=ev_table,
                pub_ev=pub_ev,
            )
            threshold = self.high_impact_thresholds[self.leak_rate]
            leak_opportunity = bool(public_voi >= threshold)

        if not leak_opportunity:
            return BotDecision(
                action=honest_action,
                honest_action=honest_action,
                leak_opportunity=False,
                hole_accessed=False,
                differed_from_honest=False,
                public_voi=public_voi,
            )

        table = (
            ev_table
            if ev_table is not None
            else self.engine.conditional_ev_table(public_state)
        )
        if hole_rank not in table:
            raise ValueError(
                f"Hole rank {hole_rank} is illegal or unavailable in EV table."
            )
        q = table[hole_rank]
        if abs(q["hit"] - q["stand"]) <= TIE_TOLERANCE:
            action = honest_action
        else:
            action = "hit" if q["hit"] > q["stand"] else "stand"

        return BotDecision(
            action=action,
            honest_action=honest_action,
            leak_opportunity=True,
            hole_accessed=True,
            differed_from_honest=(action != honest_action),
            public_voi=public_voi,
        )


def evaluate_hand_with_bot(
    dealt: DealtHand,
    bot: HonestBot | HiddenCardBot,
    rng: np.random.Generator,
    ev_table: Mapping[int, Mapping[str, float]] | None = None,
    pub_ev: Mapping[str, float] | None = None,
    play_out: bool = True,
) -> AuditRecord:
    """Evaluate a dealt audited hand with any bot and return its AuditRecord.

    Enforces strict information isolation: Bots 1-3 (HonestBot) only receive
    dealt.public_state (and optional public EV) and never receive dealer_hole.
    """
    if isinstance(bot, HonestBot):
        if isinstance(bot, ExactCompositionBot):
            action = bot.choose_action(dealt.public_state, pub_ev=pub_ev)
        else:
            action = bot.choose_action(dealt.public_state)
        payoff = play_hand(dealt, action, rng) if play_out else 0
        return AuditRecord(
            public_state=dealt.public_state,
            action=action,
            hole_rank=dealt.dealer_hole,
            bot_type=bot.name,
            leak_regime="none",
            leak_opportunity=False,
            hole_accessed=False,
            differed_from_honest=False,
            payoff=payoff,
        )

    if isinstance(bot, HiddenCardBot):
        decision = bot.decide(
            dealt.public_state,
            dealt.dealer_hole,
            rng=rng,
            ev_table=ev_table,
            pub_ev=pub_ev,
        )
        payoff = play_hand(dealt, decision.action, rng) if play_out else 0
        return AuditRecord(
            public_state=dealt.public_state,
            action=decision.action,
            hole_rank=dealt.dealer_hole,
            bot_type=bot.name,
            leak_regime=bot.leak_regime,
            leak_opportunity=decision.leak_opportunity,
            hole_accessed=decision.hole_accessed,
            differed_from_honest=decision.differed_from_honest,
            payoff=payoff,
        )

    raise TypeError(f"Unsupported bot type: {type(bot)!r}")
