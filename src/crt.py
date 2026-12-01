"""Conditional Randomization Test (CRT) scorers and p-value computation.

Implements the shared CRT framework (Candès et al., 2018) with:
- Binary-Score CRT (constructed study baseline):
  S_binary = 1 if Q(A | X, H) >= max_a Q(a | X, H) - 1e-9 else 0.
- Payoff-Weighted CRT (PW-CRT):
  w = Q(A | X, H) - Q(other | X, H).

Both scorers share identical audited sessions, EV tables, and resampled hole-card
matrices, computing p = (1 + sum_b I(T_b >= T_real)) / (B + 1) and flagging
sessions where p <= 0.05 for review.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from src.ev_engine import EVEngine
from src.simulator import (
    RANK_TO_IDX,
    RANKS,
    VALID_ACTIONS,
    AuditRecord,
    PublicState,
    get_peek_conditioned_probs,
)

DEFAULT_ALPHA: float = 0.05
DEFAULT_BINARY_TIE_TOLERANCE: float = 1e-9
_NUM_RANKS: int = len(RANKS)
_DIFF_TOL_FACTOR: float = 1e-12


@dataclass(frozen=True)
class SingleCRTResult:
    """Result of evaluating one CRT scoring method on a session."""

    method: str
    t_real: float
    resample_mean: float
    resample_std: float
    exceedances: int
    B: int
    p_value: float
    flagged: bool
    alpha: float


@dataclass(frozen=True)
class PairedCRTResult:
    """Paired Binary-Score CRT and PW-CRT results on identical sessions and resamples."""

    n_hands: int
    B: int
    alpha: float
    binary: SingleCRTResult
    pw: SingleCRTResult


def binary_decision_score(
    action: str,
    ev_for_hole: Mapping[str, float],
    tie_tolerance: float = DEFAULT_BINARY_TIE_TOLERANCE,
) -> float:
    """Compute constructed baseline Binary-Score CRT per-hand score.

    Returns 1.0 if Q(action | X, H) >= max_a Q(a | X, H) - tie_tolerance, else 0.0.
    """
    if action not in VALID_ACTIONS:
        raise ValueError(f"Invalid action {action!r}; expected {VALID_ACTIONS}.")
    best_ev = max(ev_for_hole["hit"], ev_for_hole["stand"])
    return 1.0 if ev_for_hole[action] >= best_ev - tie_tolerance else 0.0


def pw_decision_score(
    action: str,
    ev_for_hole: Mapping[str, float],
) -> float:
    """Compute proposed Payoff-Weighted CRT signed payoff margin.

    Returns w = Q(action | X, H) - Q(other | X, H).
    """
    if action not in VALID_ACTIONS:
        raise ValueError(f"Invalid action {action!r}; expected {VALID_ACTIONS}.")
    other = "stand" if action == "hit" else "hit"
    return float(ev_for_hole[action] - ev_for_hole[other])


def build_score_matrices(
    records: Sequence[AuditRecord],
    ev_tables: Sequence[Mapping[int, Mapping[str, float]]],
    tie_tolerance: float = DEFAULT_BINARY_TIE_TOLERANCE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (N, 10) per-hand per-rank score matrices for Binary CRT and PW-CRT.

    Returns:
        binary_matrix: shape (N, 10) float64 array of Binary CRT scores.
        pw_matrix: shape (N, 10) float64 array of PW-CRT signed margins.
        real_hole_indices: shape (N,) intp array of actual hole-rank indices in RANKS.
    """
    n_hands = len(records)
    if n_hands == 0:
        raise ValueError("Cannot build CRT score matrices from an empty session.")
    if len(ev_tables) != n_hands:
        raise ValueError(
            f"Length mismatch: {n_hands} records vs {len(ev_tables)} EV tables."
        )

    binary_matrix = np.zeros((n_hands, _NUM_RANKS), dtype=np.float64)
    pw_matrix = np.zeros((n_hands, _NUM_RANKS), dtype=np.float64)
    real_hole_indices = np.empty(n_hands, dtype=np.intp)

    for i, (rec, table) in enumerate(zip(records, ev_tables)):
        if rec.hole_rank not in table:
            raise ValueError(
                f"Record {i}: actual hole_rank {rec.hole_rank} missing from EV table."
            )
        real_hole_indices[i] = RANK_TO_IDX[rec.hole_rank]
        for rank, evs in table.items():
            r_idx = RANK_TO_IDX[rank]
            binary_matrix[i, r_idx] = binary_decision_score(
                rec.action, evs, tie_tolerance=tie_tolerance
            )
            pw_matrix[i, r_idx] = pw_decision_score(rec.action, evs)

    return binary_matrix, pw_matrix, real_hole_indices


def sample_hole_rank_matrix(
    public_states: Sequence[PublicState],
    B: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample an (N, B) matrix of counterfactual hole-rank indices from P(H | X).

    Each row i is sampled independently from the exact peek-conditioned
    remaining-deck distribution for public_states[i]. Impossible ranks (prob 0)
    are guaranteed never to be drawn.
    """
    n_hands = len(public_states)
    if n_hands == 0:
        raise ValueError("Cannot sample hole ranks for an empty list of states.")
    if B <= 0:
        raise ValueError(f"Number of CRT resamples B must be positive; got {B}.")

    resample_indices = np.empty((n_hands, B), dtype=np.intp)
    uniforms = rng.random((n_hands, B))

    for i, pub in enumerate(public_states):
        probs = get_peek_conditioned_probs(pub.unseen_counts, pub.dealer_upcard)
        cdf = np.cumsum(probs)
        nonzero_indices = np.flatnonzero(probs > 0.0)
        cdf[nonzero_indices[-1] :] = 1.0
        resample_indices[i] = np.searchsorted(cdf, uniforms[i], side="right")

    return resample_indices


def compute_crt_from_score_matrix(
    score_matrix: np.ndarray,
    real_hole_indices: np.ndarray,
    resample_indices: np.ndarray,
    method: str,
    alpha: float = DEFAULT_ALPHA,
) -> SingleCRTResult:
    """Evaluate CRT test statistic and Monte Carlo p-value from a prebuilt score matrix.

    Uses per-hand centered score differences delta[i, r] = S[i, r] - S[i, H_i]
    before summing across N hands so that T_b >= T_real is strictly invariant to
    arbitrary positive linear scalings (a > 0) and constant shifts (c) of scores.
    """
    if score_matrix.ndim != 2 or score_matrix.shape[1] != _NUM_RANKS:
        raise ValueError(
            f"score_matrix must have shape (N, {_NUM_RANKS}); got {score_matrix.shape}."
        )
    n_hands = score_matrix.shape[0]
    if real_hole_indices.shape != (n_hands,):
        raise ValueError(
            f"real_hole_indices must have shape ({n_hands},); got {real_hole_indices.shape}."
        )
    if resample_indices.ndim != 2 or resample_indices.shape[0] != n_hands:
        raise ValueError(
            f"resample_indices must have shape ({n_hands}, B); got {resample_indices.shape}."
        )

    B = int(resample_indices.shape[1])
    if B <= 0:
        raise ValueError("resample_indices must have at least 1 resample column.")

    row_ids = np.arange(n_hands, dtype=np.intp)
    real_per_hand = score_matrix[row_ids, real_hole_indices]
    t_real = float(real_per_hand.sum())

    # Center per hand against the observed hole card so constant shifts cancel exactly.
    delta_matrix = score_matrix - real_per_hand[:, None]
    delta_resamples = delta_matrix[row_ids[:, None], resample_indices].sum(axis=0)

    # Scale-invariant tolerance protects exact mathematical ties from float64 rounding.
    max_abs_delta = float(np.max(np.abs(delta_matrix)))
    tol = _DIFF_TOL_FACTOR * max_abs_delta * n_hands if max_abs_delta > 0.0 else 0.0

    exceedances = int(np.sum(delta_resamples >= -tol))
    p_value = (1 + exceedances) / float(B + 1)
    flagged = bool(p_value <= alpha)

    t_resamples = t_real + delta_resamples
    return SingleCRTResult(
        method=method,
        t_real=t_real,
        resample_mean=float(np.mean(t_resamples)),
        resample_std=float(np.std(t_resamples)),
        exceedances=exceedances,
        B=B,
        p_value=p_value,
        flagged=flagged,
        alpha=alpha,
    )


def run_paired_crt(
    records: Sequence[AuditRecord],
    B: int = 499,
    rng: np.random.Generator | None = None,
    engine: EVEngine | None = None,
    ev_tables: Sequence[Mapping[int, Mapping[str, float]]] | None = None,
    resample_indices: np.ndarray | None = None,
    alpha: float = DEFAULT_ALPHA,
    binary_tie_tolerance: float = DEFAULT_BINARY_TIE_TOLERANCE,
) -> PairedCRTResult:
    """Run Binary-Score CRT and PW-CRT on identical records, EV tables, and resamples."""
    n_hands = len(records)
    if n_hands == 0:
        raise ValueError("Cannot run CRT on an empty session.")

    if ev_tables is None:
        ev_eng = engine if engine is not None else EVEngine()
        tables: Sequence[Mapping[int, Mapping[str, float]]] = [
            ev_eng.conditional_ev_table(rec.public_state) for rec in records
        ]
    else:
        tables = ev_tables

    if resample_indices is None:
        if rng is None:
            raise ValueError("Must supply either rng or pre-sampled resample_indices.")
        resamples = sample_hole_rank_matrix(
            [rec.public_state for rec in records], B=B, rng=rng
        )
    else:
        resamples = resample_indices
        B = int(resamples.shape[1])

    binary_matrix, pw_matrix, real_hole_indices = build_score_matrices(
        records, tables, tie_tolerance=binary_tie_tolerance
    )
    binary_res = compute_crt_from_score_matrix(
        binary_matrix,
        real_hole_indices,
        resamples,
        method="binary_crt",
        alpha=alpha,
    )
    pw_res = compute_crt_from_score_matrix(
        pw_matrix,
        real_hole_indices,
        resamples,
        method="pw_crt",
        alpha=alpha,
    )
    return PairedCRTResult(
        n_hands=n_hands,
        B=B,
        alpha=alpha,
        binary=binary_res,
        pw=pw_res,
    )
