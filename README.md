# CS 215 — Payoff-Weighted and Hybrid Conditional Randomization Tests (PW-CRT) for Hidden-Card Influence in Blackjack

**Authors:** Vhon Raven Dingal & Markrey Shimizu  
**Program:** BS Computer Science, University of Southeastern Philippines  

## Overview

This repository implements a simulated single-deck Blackjack environment, exact expected-value (EV) dynamic programming engine, honest and adversarial bot policies, Conditional Randomization Test (CRT) scorers, and an interactive Balatro-themed live demonstration UI for auditing hidden-card influence.

**December 4, 2026.** All benchmark phases are complete—including the Phase 8 pilot (`seed = 821608`), calibration history (`907301` primary REVISE, `907304` diagnostic, `907306` 750-batch confirmation, `2151301` 5-method GO), the held-out `seed = 907303` final benchmark (`500` sessions/condition, `B = 1,999`, `34,000` paired rows across `68` conditions), the IEEE case study tools, and the live interactive demo (`tools/live_demo.py`).

### Evaluated CRT Statistics (Non-ML, Shared Resample Matrix)

1. **Binary-Score CRT (Study Baseline):** Scores `1` if `Q(A | X, H) >= max_a Q(a | X, H) - 1e-9`, else `0`.
2. **Original PW-CRT:** Signed expected-payoff margin `w = Q(A | X, H) - Q(other | X, H)`.
3. **Filtered PW-CRT:** Deterministic public-state mask (`keep_hand`) zeroing out the ~35% of hands where every peek-legal hole rank favors the same action ([payoff-filter-experiment.md](docs/payoff-filter-experiment.md)).
4. **Normalized PW-CRT:** Standardizes each retained hand's score by its exact null mean and standard deviation under `P(H | X)`.
5. **Exact Hybrid Omnibus CRT (`max(Z_binary, Z_filtered_pw)`):** Standardizes Binary and Filtered PW session totals using exact analytical null moments from `P(H | X)` inside the **same** CRT resample matrix—requiring **zero machine learning** and zero tuned parameters while preserving exact finite-sample validity.

---

## Held-Out Final Benchmark Highlights (`seed = 907303`, 500 Sessions, `B = 1,999`)

Full 68-condition results and paired 95% bootstrap intervals are in [the hybrid-stealth benchmark report](docs/hybrid-stealth-experiment.md), [the complete condition CSV](docs/hybrid-stealth-final-conditions.csv), and [the calibration record](docs/hybrid-stealth-calibration.json).

- **Honest False-Alarm Rates (12 cells: Basic Strategy, Hi-Lo Counter, Exact Composition across `N ∈ {25, 50, 100, 200}`):**
  - Binary CRT: `2.0%–4.6%` (`2.4%–3.6%` at `N = 100`)
  - Original PW-CRT: `2.8%–5.6%`
  - Filtered PW-CRT: `3.4%–5.8%`
  - Normalized PW-CRT: `3.4%–7.4%`
  - Exact Hybrid CRT: `3.0%–6.4%` (`4.0%–5.2%` at `N = 100`)

| Regime / Condition | Binary | Orig PW | Filtered PW | Exact Hybrid | Hybrid − Binary [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform 25%, `N = 100` | 56.4% | 36.6% | 46.2% | **56.0%** | −0.4 pp `[−2.4, +1.6]` |
| Uniform 25%, `N = 200` | 80.4% | 61.0% | 69.0% | **79.4%** | −1.0 pp `[−2.8, +0.8]` |
| Uniform 50%, `N = 50` | 79.6% | 58.8% | 67.8% | **79.6%** | +0.0 pp `[−2.0, +2.0]` |
| Targeted 10%, `N = 100` | 29.2% | 28.6% | 35.6% | **35.8%** | **+6.6 pp** `[+3.8, +9.6]` |
| Targeted 25%, `N = 25` | 37.2% | 40.8% | 50.0% | **49.2%** | **+12.0 pp** `[+8.6, +15.4]` |
| Targeted 25%, `N = 50` | 67.8% | 61.2% | 71.8% | **74.0%** | **+6.2 pp** `[+3.4, +9.2]` |
| Stealth `δ = 0.25`, `N = 25` (11.5% changed) | 43.0% | 51.0% | 64.4% | **58.6%** | **+15.6 pp** `[+11.8, +19.4]` |
| Stealth `δ = 0.35`, `N = 50` (7.7% changed) | 43.2% | 50.6% | 61.2% | **59.0%** | **+15.8 pp** `[+12.2, +19.4]` |
| Stealth `δ = 0.35`, `N = 100` (7.6% changed) | 72.8% | 78.0% | 87.6% | **85.8%** | **+13.0 pp** `[+10.0, +16.2]` |
| Stealth `δ = 0.50`, `N = 200` (3.0% changed) | 34.4% | 45.4% | 50.2% | **47.0%** | **+12.6 pp** `[+9.2, +16.2]` |

- **Sample Efficiency (`>= 80%` detection):** Filtered PW and Exact Hybrid cut the minimum tested `N` in half across `StealthThresholdBot` `δ ∈ {0.15, 0.25, 0.35}` (`25 vs. 50`, `50 vs. 100`, `100 vs. 200`).

---

## Interactive Balatro Live Demo (`tools/live_demo.py`)

A zero-extra-dependency, single-screen (`100vh`) local web demo that runs **100% live** on fresh OS-random seeds (`secrets.randbits(31)`) with zero premade replays or retained sessions:

```powershell
.\.venv\Scripts\python.exe tools/live_demo.py
```
*(Optional flags: `--port 8765`, `--no-browser`)*

- **`YOU PLAY` Mode:** Play Blackjack live against the CRT Auditor (`H` = Hit, `S` = Stand, `P` = Illegal Hole-Card Peek with exact conditional EV hint, `Space` = Next Hand).
- **`LIVE BOT` Mode:** Watch any of the 6 policies (`Basic`, `Hi-Lo`, `Exact`, `Uniform`, `Targeted`, `Stealth`) play fresh dealt hands live with a **stepped rotary dial/knob** for `Rate / δ` (`0.10..1.00`), **`STEP +1 / +5 / +10`**, **`AUTO-PLAY`** (`1× / 2× / 4× / MAX`), and **`TARGET N`** auto-stop (`25 / 50 / 100 / 200 / ∞`).
- **Live Auditor HUD:** Balatro-style **Blue (`Z_binary`) `max` Red (`Z_filtered`) → Gold (`T_hybrid`)** readout, live p-value trajectory SVG, live null resample histogram with exact exceedance tail (`Tail: k / B -> p`), and a toggleable 10-rank `P(H | X)` & EV modal.

---

## Frozen Game Rules

- **Deck:** Single 52-card deck freshly shuffled per audited decision.
- **Revealed Prefix:** Random prefix of 0–25 face-up cards dealt to the public discard tray before each hand.
- **Dealer Peek:** All dealer upcards (2–Ace) with American dealer-peek rules. Natural blackjacks (player or dealer) end automatically and are not logged. When play continues, peek conditioning zeros out impossible hole ranks (Ace under 10-value upcard; 10-value under Ace upcard) and renormalizes.
- **Actions & Continuation:** Initial decision is strictly `hit` or `stand`. After an initial `hit`, play follows a fixed continuation policy (`hit < 17`, `stand >= 17`).
- **Dealer Policy:** Dealer stands on all 17s (S17), with proper soft/hard Ace handling.
- **Wager:** Fixed 1-unit wager (win = `+1`, loss = `-1`, tie = `0`). No splitting, doubling, surrender, insurance, variable bets, or continuous shoes.

---

## Repository Layout

```text
blackjack-pw-crt/
├── configs/
│   └── experiment_config.json            # Frozen game, CRT, and experiment parameters
├── docs/
│   ├── hybrid-stealth-calibration.json   # 250-batch 5-method calibration (seed 2151301, GO)
│   ├── hybrid-stealth-experiment.md      # Held-out Hybrid & Stealth benchmark report
│   ├── hybrid-stealth-final-conditions.csv
│   ├── hybrid-stealth-final-manifest.json
│   ├── mac-handoff.md                    # Teammate handoff & verification notes
│   ├── payoff-filter-conditions.csv      # 250-batch Filtered PW dev comparison
│   ├── payoff-filter-experiment.md
│   ├── payoff-filter-manifest.json
│   ├── phase9-protocol.md                # Release protocol & calibration history
│   ├── phase10-case-study.md             # IEEE-style case study manuscript source
│   └── phase10-demo.md                   # CLI demo & Phase 11 speaking cues
├── results/                              # Generated experiment outputs (git-ignored)
├── src/
│   ├── __init__.py
│   ├── simulator.py                      # Blackjack hand simulator and deck/peek rules
│   ├── ev_engine.py                      # Exact Conditional EV and Public EV engine
│   ├── bots.py                           # 4-bot hierarchy (Basic, Hi-Lo, Exact, Hidden-Card)
│   ├── crt.py                            # Binary-Score CRT and PW-CRT scorers
│   ├── pipeline.py                       # Pilot, calibration, and canonical final runner
│   ├── analysis.py                       # Validated tables, paired intervals, and figures
│   ├── payoff_filter_experiment.py       # Public-only dead-hand filter dev experiment
│   └── hybrid_stealth_experiment.py      # StealthThresholdBot & Exact Hybrid CRT runner
├── tools/
│   ├── assets/                           # Balatro card-front and card-back sprite sheets
│   ├── live_demo.py                      # Interactive 100% live Balatro CRT demo server
│   ├── plot_final_figures.py             # Final Matplotlib figure generator
│   └── build_case_study.py               # Two-column IEEE PDF compiler (ReportLab)
├── tests/
│   ├── test_validation_gates.py          # Scaffold test + 8 pre-benchmark validation gates
│   ├── test_pipeline.py
│   ├── test_analysis.py
│   ├── test_payoff_filter.py
│   ├── test_hybrid_stealth.py
│   └── test_live_demo.py                 # Live demo unit, exceedance, & HTTP endpoint tests
├── pyproject.toml
├── .gitignore
└── README.md
```

---

## Setup & Testing

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
.\.venv\Scripts\pytest -v
```

---

## Reproduction Commands

### Phase 8 Pilot & Canonical Phase 9 Pipeline

```powershell
.\.venv\Scripts\python.exe -m src.pipeline --smoke --workers 2 --output results/phase8-smoke
.\.venv\Scripts\python.exe -m src.pipeline --workers 6 --output results/phase8-pilot
.\.venv\Scripts\python.exe -m src.pipeline --calibration --workers 8 --output results/phase9-calibration
```

### Filtered PW-CRT, Exact Hybrid CRT & Held-Out Benchmark (`seed = 907303`)

```powershell
.\.venv\Scripts\python.exe -m src.hybrid_stealth_experiment --mode calibration --batches 250 --resamples 1999 --workers 12 --output results/hybrid-stealth-calibration
.\.venv\Scripts\python.exe -m src.hybrid_stealth_experiment --mode final --batches 500 --resamples 1999 --workers 12 --calibration-results results/hybrid-stealth-calibration --output results/hybrid-stealth-final
```

### Phase 10 Figures & IEEE Case Study PDF

```powershell
.\.venv\Scripts\python.exe -m pip install reportlab
.\.venv\Scripts\python.exe tools/plot_final_figures.py --input docs/hybrid-stealth-final-conditions.csv --output results/phase10-final-figures
.\.venv\Scripts\python.exe tools/build_case_study.py --final-table docs/hybrid-stealth-final-conditions.csv --figures-dir results/phase10-final-figures --output output/pdf/CS215_Blackjack_PWCRT_Case_Study_Final.pdf
```

See [verified demo commands and speaker cues](docs/phase10-demo.md).

---

## Scientific Guardrails

- **Methodological Attribution:** The Conditional Randomization Test framework is credited to Candès et al. (2018); power sensitivity to test-statistic choice follows Katsevich and Ramdas (2022).
- **Study Baseline:** The Binary-Score CRT is a constructed study baseline designed for controlled comparison under identical sessions, EV tables, and resampled hole-card matrices.
- **Empirical Scope:** All claims are scoped to the frozen simulated single-deck rules and evaluated policies (`seed = 907303`, 500 sessions/condition).
- **Interpretation of Flags:** A statistically significant CRT result (`p <= 0.05`) indicates statistical dependence between player decisions and the hidden hole card and flags sessions for review rather than proving real-world cheating.
