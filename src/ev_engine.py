"""Exact Expected Value (EV) engine for Blackjack PW-CRT.

Computes:
- Conditional EV Q(a | X, H) for a given public state X, dealer hole rank H, and action a.
- Public EV as the exact probability-weighted average over legal peek-conditioned
  remaining hole ranks.
- State caching for exact EV lookups and dynamic verification.
"""
