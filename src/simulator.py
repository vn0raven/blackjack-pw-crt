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
