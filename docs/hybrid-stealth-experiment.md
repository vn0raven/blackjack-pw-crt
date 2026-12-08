# Stealth EV-Threshold Adversary and Exact Hybrid CRT Benchmark

**Branch:** `feat/hybrid-stealth-crt`  
**Date:** December 2, 2026

This extension evaluates two non-ML additions alongside the canonical Binary-Score CRT and PW-CRT:

1. **Economically Rational Stealth Adversary (`StealthThresholdBot`):** Peeks at the hidden hole card and deviates from Basic Strategy only when the realized EV gain `Q(best | X, H) - Q(honest | X, H) >= delta`, tested at `delta in {0.15, 0.25, 0.35, 0.50}`.
2. **Non-ML Hybrid & Variance-Normalized PW-CRT Scorers:**
   - **Filtered PW-CRT (`filtered`):** Zeros out hands where every peek-legal hole rank favors the same action (public-state filter `keep_hand`).
   - **Variance-Normalized Filtered PW-CRT (`norm_pw`):** Standardizes each retained hand's score by its exact null mean and standard deviation under `P(H | X)`.
   - **Exact CRT Omnibus (`hybrid`):** Evaluates `T = max(Z_binary, Z_filtered_pw)` using exact analytical session null moments from `P(H | X)` inside the **same** CRT resample matrix, preserving exact finite-sample exchangeability without machine learning or tuned parameters.

## 1. Honest-Player Calibration (`seed 2151301`, 250 batches, `B = 1,999`)

- **Decision:** **`GO`** (`0` crossings across all 60 `(N, bot, method)` checks at Bonferroni cutoff `0.05 / 60`, and `0` crossings across the 24 `(binary, hybrid)` checks at `0.05 / 24`).
- **Observed False-Alarm Ranges (12 honest cells):**
  - Binary CRT: `2.4%–5.2%`
  - Original PW-CRT: `2.4%–5.6%`
  - Filtered PW-CRT: `2.8%–6.8%`
  - Normalized PW-CRT: `3.2%–6.4%`
  - Exact Hybrid CRT: `3.6%–6.4%`

Full per-cell counts, Wilson intervals, and exact binomial p-values are recorded in [hybrid-stealth-calibration.json](hybrid-stealth-calibration.json).

## 2. Held-Out Final Benchmark (`seed 907303`, 500 batches, `B = 1,999`, 34,000 paired rows)

Complete 68-condition summary and paired 95% bootstrap intervals (`5,000` batch resamples, `seed 2151206`) are in [hybrid-stealth-final-conditions.csv](hybrid-stealth-final-conditions.csv) and [hybrid-stealth-final-manifest.json](hybrid-stealth-final-manifest.json).

> **Provenance Note:** `docs/hybrid-stealth-final-manifest.json` records `git_revision` `60b386d` (the parent merge commit) because the held-out run was executed immediately before committing `src/hybrid_stealth_experiment.py` in `069c19c`. `execute()` now enforces a clean working tree by default (`--allow-dirty` to override).

### Highlights

- **Honest False-Alarm Rates (12 cells, 500 sessions each):**
  - Binary CRT: `2.0%–4.6%`
  - Original PW-CRT: `2.8%–5.6%`
  - Filtered PW-CRT: `3.4%–5.8%`
  - Normalized PW-CRT: `3.4%–7.4%`
  - Exact Hybrid CRT: `3.0%–6.4%` (`4.0%–5.2%` at `N = 100`)
- **Uniform Leaks (PW-CRT's historical weak point):**
  - `N = 50, 50% uniform`: Binary `79.6%`, PW `58.8%`, Filtered `67.8%`, **Hybrid `79.6%`** (`0.0 pp` vs Binary, `+11.8 pp` vs Filtered).
  - `N = 100, 25% uniform`: Binary `56.4%`, PW `36.6%`, Filtered `46.2%`, **Hybrid `56.0%`** (`-0.4 pp` vs Binary, `+9.8 pp` vs Filtered).
  - `N = 200, 25% uniform`: Binary `80.4%`, PW `61.0%`, Filtered `69.0%`, **Hybrid `79.4%`** (`-1.0 pp` vs Binary, `+10.4 pp` vs Filtered).
- **High-Impact Targeted Leaks:**
  - `N = 25, 25% high_impact`: Binary `37.2%`, Filtered `50.0%`, **Hybrid `49.2%`** (`+12.0 pp` vs Binary, 95% CI `[+8.6, +15.4]`).
  - `N = 50, 25% high_impact`: Binary `67.8%`, Filtered `71.8%`, **Hybrid `74.0%`** (`+6.2 pp` vs Binary, 95% CI `[+3.4, +9.2]`).
  - `N = 100, 10% high_impact`: Binary `29.2%`, Filtered `35.6%`, **Hybrid `35.8%`** (`+6.6 pp` vs Binary, 95% CI `[+3.8, +9.6]`).
- **Stealth EV-Threshold Cheater (`StealthThresholdBot`):**
  - `N = 25, delta = 0.25` (`11.5%` changed actions): Binary `43.0%`, Filtered `64.4%`, **Hybrid `58.6%`** (`+15.6 pp` vs Binary, 95% CI `[+11.8, +19.4]`).
  - `N = 50, delta = 0.35` (`7.7%` changed actions): Binary `43.2%`, Filtered `61.2%`, **Hybrid `59.0%`** (`+15.8 pp` vs Binary, 95% CI `[+12.2, +19.4]`).
  - `N = 100, delta = 0.35` (`7.6%` changed actions): Binary `72.8%`, Filtered `87.6%`, **Hybrid `85.8%`** (`+13.0 pp` vs Binary, 95% CI `[+10.0, +16.2]`).
  - `N = 200, delta = 0.50` (`3.0%` changed actions): Binary `34.4%`, Filtered `50.2%`, **Hybrid `47.0%`** (`+12.6 pp` vs Binary, 95% CI `[+9.2, +16.2]`).

## 3. Reproduce

```powershell
python -m unittest tests/test_hybrid_stealth.py -v
python -m src.hybrid_stealth_experiment --mode calibration --batches 250 --resamples 1999 --workers 12 --output results/hybrid-stealth-calibration
python -m src.hybrid_stealth_experiment --mode final --batches 500 --resamples 1999 --workers 12 --calibration-results results/hybrid-stealth-calibration --output results/hybrid-stealth-final
```
