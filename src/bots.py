"""4-bot decision hierarchy and leak regimes for Blackjack PW-CRT.

Bots:
- Bot 1: Basic Strategy (no hole-card access).
- Bot 2: Hi-Lo Card Counter (no hole-card access).
- Bot 3: Exact Composition Counter (public EV maximization; no hole-card access).
- Bot 4: Hidden-Card Bot supporting Uniform leak rates and High-Impact Targeted
  leak regimes using a frozen dev-set threshold.

Strict information isolation ensures Bots 1-3 cannot read the dealer hole rank H.
"""
