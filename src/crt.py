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
