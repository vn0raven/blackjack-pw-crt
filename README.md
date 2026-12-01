# CS 215 — Payoff-Weighted Conditional Randomization Test (PW-CRT) for Hidden-Card Influence in Blackjack

**Authors:** Bon Dingal & Mac Shimizu  
**Program:** BS Computer Science, University of Southeastern Philippines  

## Overview

This repository implements the simulation environment, exact expected-value (EV) engine, 4-bot decision hierarchy, and Conditional Randomization Test (CRT) benchmark for evaluating hidden-card influence in Blackjack.

**December 2, 2026.** The pilot, calibration confirmations, and the held-out `seed = 907303` final benchmark (`500` sessions/condition, `B = 1,999`, `34,000` paired rows across `68` conditions) are complete. See [the hybrid-stealth final benchmark report](docs/hybrid-stealth-experiment.md), [the complete final condition table](docs/hybrid-stealth-final-conditions.csv), and [Mac’s handoff notes](docs/mac-handoff.md).

This repository evaluates Binary-Score CRT, Original PW-CRT, public-only [Filtered PW-CRT](docs/payoff-filter-experiment.md), Normalized PW-CRT, and Exact Hybrid CRT (`max(Z_binary, Z_filtered_pw)`) across honest bots, Uniform/Targeted leaks, and `StealthThresholdBot`.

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
│   ├── pipeline.py              # Pilot, calibration, and final benchmark runner
│   └── analysis.py              # Validated tables, paired intervals, and figures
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

## Phase 8 pilot

Run the tests before starting the pilot. Use a new output directory for each
invocation.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.pipeline --smoke --workers 2 --output results/phase8-smoke
.\.venv\Scripts\python.exe -m src.pipeline --workers 6 --output results/phase8-pilot
```

The full pilot uses 100 independent batches, the configured four session
lengths, and 499 resamples. Within a batch, the conditions share deals, EV
tables, and sampled hole ranks. Short sessions use prefixes of the longest
session. Uniform leak rates reuse random draws. The default hidden-card
fallback is Basic Strategy. Use `--fallback exact_composition` only for a
separate control run.

Accept an output directory as complete when it has `manifest.json` with
`"status": "complete"` and no `INCOMPLETE` marker. It contains
`paired_sessions.csv`, `condition_summary.csv`, and `profiles.csv`. The
summary reports realized hole-card use and paired bootstrap intervals for
flag-rate differences. Profiles record each worker's resident memory using
10 ms sampling and stage boundary measurements. They include memory already
resident at the beginning of each stage and can miss shorter spikes.

### Pilot checkpoint

**REVISE before freezing the final protocol.** The pilot ran on clean
revision `dacff61` with seed `821608`, six workers, and the Basic Strategy
fallback. It produced 5,200 paired rows across 52 conditions in 254.8 seconds.
Honest-bot flag rates ranged from 2–10% for Binary CRT and 5–11% for PW-CRT
across the 12 bot and session-length combinations. These are estimates from
100 sessions per condition. Review calibration on independent development
seeds before freezing the protocol.

At 10% targeted use and 100 decisions, Binary CRT flagged 31% and PW-CRT
flagged 40% (paired difference +9 percentage points, exploratory 95%
interval 0 to +19). At 25% targeted use and 100 decisions, Binary CRT
flagged 97% and PW-CRT flagged 89% (−8 points, interval −14 to −3).
The largest realized leak-rate difference between regimes was 2.2 points
at 25% nominal use and 25 decisions. Compare the complete condition grid
before interpreting differences in detection.

The maximum observed per-worker working sets were 288 MiB during EV
precomputation and 267 MiB during CRT scoring. Median stage times were
14.41 seconds for EV and 0.29 seconds for CRT under six-worker concurrency.
These working sets include resident memory from earlier stages. The final
benchmark and its held-out seeds remain untouched.

## Phase 9 calibration and final benchmark

See the [frozen release and analysis protocol](docs/phase9-protocol.md) for
the seed namespaces, calibration criteria, and verification requirements.
Run the following from a clean Phase 9 revision. Use a new output directory
for each run.

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m src.pipeline --final-smoke --workers 2 --output results/phase9-smoke
.\.venv\Scripts\python.exe -m src.pipeline --calibration --workers 8 --output results/phase9-calibration
.\.venv\Scripts\python.exe -m src.pipeline --final --workers 8 --calibration-results results/phase9-calibration --output results/phase9-final
```

Final mode requires a complete GO calibration from the same revision.
To resume an interrupted run, repeat its command with `--resume`. The
runner reuses the batch checkpoint files and the frozen seed mapping.

## Phase 10 analysis and case study

Use a new output directory for each analysis. The report's evidence label
comes from the source manifest. Pilot and calibration outputs remain
separate from held-out results.

```powershell
.\.venv\Scripts\python.exe -m src.analysis --run results/phase8-pilot --output results/phase10-analysis/pilot
.\.venv\Scripts\python.exe -m src.analysis --run results/phase9-calibration --output results/phase10-analysis/calibration
```

The CLI exports the complete condition and stage-profile tables, the
minimum tested session lengths reaching 80% detection, and PNG/PDF charts.
Analysis uses 5,000 paired bootstrap draws with common batch indices.
Intervals are pointwise. Use the analysis manifest to identify the input
revision, evidence type, and bootstrap seed.

The [final case study source](docs/phase10-case-study.md) covers the pilot, calibration history, Filtered PW-CRT development run, and the held-out `seed = 907303` final benchmark. Install ReportLab in the project environment to generate the final figures and compile the IEEE PDF:

```powershell
.\.venv\Scripts\python.exe -m pip install reportlab
.\.venv\Scripts\python.exe tools/plot_final_figures.py --input docs/hybrid-stealth-final-conditions.csv --output results/phase10-final-figures
.\.venv\Scripts\python.exe tools/build_case_study.py --final-table docs/hybrid-stealth-final-conditions.csv --figures-dir results/phase10-final-figures --output output/pdf/CS215_Blackjack_PWCRT_Case_Study_Final.pdf
```

See the [verified demo commands and speaker cues](docs/phase10-demo.md).

## Scientific Guardrails

- **Methodological Attribution:** The Conditional Randomization Test framework is credited to Candès et al. (2018).
- **Study Baseline:** The Binary-Score CRT is a constructed study baseline designed for controlled comparison under identical sessions, EV tables, and resampled hole-card matrices.
- **Empirical Scope:** No claims of relative performance improvement are made prior to empirical validation across the pilot and final benchmark runs.
- **Interpretation of Flags:** A statistically significant CRT result (`p <= 0.05`) indicates statistical dependence between player decisions and the hidden hole card and flags sessions for review rather than proving real-world cheating.
