# CS 215 — Payoff-Weighted Conditional Randomization Test (PW-CRT) for Hidden-Card Influence in Blackjack

**Authors:** Bon Dingal & Mac Shimizu  
**Program:** BS Computer Science, University of Southeastern Philippines  

## Overview

This repository implements the simulation environment, exact expected-value (EV) engine, 4-bot decision hierarchy, and Conditional Randomization Test (CRT) benchmark for evaluating hidden-card influence in Blackjack.

## Frozen Game Rules

- **Deck:** Single 52-card deck freshly shuffled per audited decision.
- **Revealed Prefix:** Random prefix of 0–25 face-up cards dealt to the public discard tray before each hand.
- **Dealer Peek:** All dealer upcards (2–Ace) with American dealer-peek rules. Natural blackjacks (player or dealer) end automatically and are not logged. When play continues, peek conditioning zeros out impossible hole ranks (Ace under 10-value upcard; 10-value under Ace upcard) and renormalizes.
- **Actions & Continuation:** Initial decision is strictly `hit` or `stand`. After an initial `hit`, play follows a fixed continuation policy (`hit < 17`, `stand >= 17`).
- **Dealer Policy:** Dealer stands on all 17s (S17), with proper soft/hard Ace handling.
- **Wager:** Fixed 1-unit wager (win = `+1`, loss = `-1`, tie = `0`). No splitting, doubling, surrender, insurance, variable bets, continuous shoes, or GUI.

## Repository Layout

```text
blackjack-pw-crt/
├── configs/
│   └── experiment_config.json   # Frozen game, CRT, and experiment parameters
├── results/                     # Generated experiment outputs (git-ignored)
├── src/
│   ├── __init__.py
│   ├── simulator.py             # Blackjack hand simulator and deck/peek rules
│   ├── ev_engine.py             # Exact Conditional EV and Public EV engine
│   ├── bots.py                  # 4-bot hierarchy and leak regimes
│   ├── crt.py                   # Binary-Score CRT and PW-CRT implementations
│   ├── pipeline.py              # Pilot and final benchmark runner
│   └── analysis.py              # Calibration checks and plotting utilities
├── tests/
│   └── test_validation_gates.py # Scaffold test + 8 pre-benchmark validation gates
├── pyproject.toml
├── .gitignore
└── README.md
```

## Setup & Testing

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
.\.venv\Scripts\pytest -v
```

## Scientific Guardrails

- **Methodological Attribution:** The Conditional Randomization Test framework is credited to Candès et al. (2018).
- **Study Baseline:** The Binary-Score CRT is a constructed study baseline designed for controlled comparison under identical sessions, EV tables, and resampled hole-card matrices.
- **Empirical Scope:** No claims of relative performance improvement are made prior to empirical validation across the pilot and final benchmark runs.
- **Interpretation of Flags:** A statistically significant CRT result (`p <= 0.05`) indicates statistical dependence between player decisions and the hidden hole card and flags sessions for review rather than proving real-world cheating.
