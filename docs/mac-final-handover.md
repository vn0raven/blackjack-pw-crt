# CS 215 Final Handover for Markrey Shimizu

**Date:** December 8, 2026  
**Authors:** Vhon Raven Dingal & Markrey Shimizu (BS Computer Science, University of Southeastern Philippines)  
**Target Submission:** December 10, 2026 at 6:00 PM PHT (Official deadline: 11:59 PM PHT)

---

## 1. Current Project Status

All phases (1–10) are complete, verified, and ready for Phase 11 presentation and submission:

- **Held-Out Benchmark (`seed = 907303`, frozen):** `500` sessions/condition, `B = 1,999`, `34,000` paired rows across `68` conditions (`498.53 s` on `12` workers).
  - Canonical CSV: [docs/hybrid-stealth-final-conditions.csv](hybrid-stealth-final-conditions.csv)
  - Canonical Manifest: [docs/hybrid-stealth-final-manifest.json](hybrid-stealth-final-manifest.json)
  - Pre-release Calibration (`seed = 2151301`, `GO`, `0/60` Bonferroni crossings): [docs/hybrid-stealth-calibration.json](hybrid-stealth-calibration.json)
- **Test Suite:** `.\.venv\Scripts\pytest.exe -v` passes **41/41 tests** (including the new clean-git-tree guard in `tests/test_hybrid_stealth.py` and live demo HTTP endpoint tests in `tests/test_live_demo.py`).
- **Final IEEE Case Study PDF:** Compiled to a balanced **4-page** PDF at `output/pdf/CS215_Blackjack_PWCRT_Case_Study_Final.pdf` with full-width legible `Fig. 2` and `Fig. 3`, crisp Unicode math (`⫫`, `H̃`, `α`, `δ`, `μ`, `σ`, `τ`, `∈`), and verified tables.

*(Note: [docs/mac-handoff.md](mac-handoff.md) is kept as an archived December 2 pre-release snapshot.)*

---

## 2. What Was Polished Since `cb79a53`

1. **Paper Manuscript ([docs/phase10-case-study.md](phase10-case-study.md)):**
   - Accounted for **Normalized PW-CRT** in Section VII (`3.4%–7.4%` honest FPR, peaking at `7.4%` on Basic Strategy at `N = 200`; per-hand variance normalization flattened payoff-magnitude weights and trailed Filtered PW-CRT on targeted/stealth regimes, e.g., `58.8%` vs. `71.8%` on Targeted 25%, `N = 50`).
   - Qualified gain ranges accurately: `+4.6` to `+12.0 pp` in **non-saturated partial targeted leaks** (`0.0` to `+12.0 pp` overall), and `+11.6` to `+15.8 pp` in **moderate-power stealth regimes** (`0.0` to `+15.8 pp` overall, including `+5.4` to `+8.0 pp` at `δ = 0.50`, `N = 25–100`).
   - Added the explicit `VOI(X)` formula in Section VI, corrected `N = 200` retention from `65.0%` to `65.1%` (`0.65067`), noted nested batch prefixes across `N ∈ {25, 50, 100, 200}`, tightened EV precomputation complexity to `O(R^2 (U + N))` (noting `U` scales with `N`), noted `Basic Strategy` fallback for adversarial bots in Section IV, and explained the `200` vs. `>200` boundary in Table III (`79.4%` vs. `80.4%` on `Uniform 25%` at `N = 200`).
2. **Figures & PDF Builder ([tools/plot_final_figures.py](../tools/plot_final_figures.py), [tools/build_case_study.py](../tools/build_case_study.py)):**
   - Added `80% target` to `Fig. 2`'s legend (`ncols=5`), switched stealth titles to `δ`, and bumped subplot/axis/tick/legend font sizes.
   - Added a full-width `PageTemplate` so `Fig. 2` and `Fig. 3` sit cleanly on Page 3 without crowding, restored proper Unicode math/typography (`times.ttf` + `seguisym.ttf`), fixed `10^−9` / `R^2` superscripts, and defined `OPW`/`FPW` in Table II.
3. **Reproducibility & Docs:**
   - Added clean-git-tree guard (`--allow-dirty` override) to `src/hybrid_stealth_experiment.py` + unit test in `tests/test_hybrid_stealth.py`.
   - Documented the `60b386d` / `069c19c` manifest provenance in [docs/hybrid-stealth-experiment.md](hybrid-stealth-experiment.md).
   - Added `docs = ["reportlab", "pillow"]` to [pyproject.toml](../pyproject.toml) and standardized [README.md](../README.md).

---

## 3. Complete Submission Package Inventory

| Artifact | Path (relative to repo root) |
| --- | --- |
| **Final IEEE Paper PDF (4 pages)** | `output/pdf/CS215_Blackjack_PWCRT_Case_Study_Final.pdf` |
| **All-in-One Submission ZIP** | `output/CS215_Blackjack_PWCRT_Submission_Bundle.zip` |
| **Final Figures (PNG + PDF)** | `results/phase10-final-figures/fig1_honest_false_alarms.{png,pdf}`<br>`results/phase10-final-figures/fig2_detection_power.{png,pdf}`<br>`results/phase10-final-figures/fig3_paired_differences.{png,pdf}` |
| **Held-Out Final Benchmark (`seed 907303`)** | `docs/hybrid-stealth-final-conditions.csv`<br>`docs/hybrid-stealth-final-manifest.json`<br>`docs/hybrid-stealth-experiment.md` |
| **Calibration Record (`seed 2151301`, GO)** | `docs/hybrid-stealth-calibration.json` |
| **Filtered PW-CRT Dev Benchmark (`seed 2151203`)** | `docs/payoff-filter-conditions.csv`<br>`docs/payoff-filter-manifest.json`<br>`docs/payoff-filter-experiment.md` |
| **Protocol, Paper Source & Demo Cues** | `docs/phase9-protocol.md`<br>`docs/phase10-case-study.md`<br>`docs/phase10-demo.md` |

---

## 4. Mac's Phase 11 Presentation & Defense Guide

### Speaking Role (Recap from [phase10-demo.md](phase10-demo.md))
- **Bon:** Problem setup (raw win-rate vs. conditional `A ⫫ H | X`), American dealer-peek conditioning `P(H | X)`, constructed Binary-Score CRT baseline, calibration history (`907301` `24/250` REVISE → `907304` `11/250` → `907306` `44/750` → `2151301` `0/60` GO), and live `pytest` / smoke demo.
- **Mac:**
  1. **Original PW-CRT (`Q(A | X, H) − Q(other | X, H)`):** Why linear payoff weighting alone trailed Binary by up to `20.8 pp` under uniform leaks (~35% non-informative "dead" hands add pure null variance).
  2. **Filtered PW-CRT:** Deterministic public-only mask (`keep_hand`) retaining `65.1%` of hands at `N = 200`, recovering `+9.6 pp` at `N = 100, 25%` uniform.
  3. **Exact Hybrid Omnibus CRT (`max(Z_binary, Z_filtered_pw)`):** Zero-ML analytical `(μ, σ)` standardization inside the shared resample matrix, preserving finite-sample validity.
  4. **`StealthThresholdBot` & Figs. 1–3 Walkthrough:**
     - **Honest FPR (Fig. 1 / Table I):** `2.0%–4.6%` Binary vs. `3.0%–6.4%` Hybrid (`4.0%–5.2%` at `N = 100`). Note that `Normalized PW-CRT` reached `3.4%–7.4%` (`7.4%` on Basic Strategy, `N = 200`) and flattened payoff weights, so Filtered/Hybrid are preferred.
     - **Uniform Parity (Fig. 2):** `56.0%` vs. `56.4%` (`N = 100, 25%`); `79.6%` vs. `79.6%` (`N = 50, 50%`); `79.4%` vs. `80.4%` (`N = 200, 25%`, `−1.0 pp`, CI `[−2.8, +0.8]`, explaining `200` vs. `>200` in Table III).
     - **Targeted & Stealth Gains (Figs. 2–3 / Tables II–III):** `+4.6` to `+12.0 pp` in non-saturated partial targeted leaks (`0.0` to `+12.0 pp` overall); `+11.6` to `+15.8 pp` in moderate-power stealth regimes (`0.0` to `+15.8 pp` overall, including `+5.4` to `+8.0 pp` at `δ = 0.50, N = 25–100`) and **`2×` sample efficiency** across `δ ∈ {0.15, 0.25, 0.35}`.
     - **Honest Caveat:** `~1–2 pp` of Hybrid's raw edge reflects Binary's discrete-tie conservatism, whereas the `+12` to `+21 pp` stealth gains and `2×` sample efficiency come from payoff-magnitude sensitivity.

---

## 5. Quick PowerShell Commands for Mac

```powershell
# 1. Sync latest main (preserve any local edits first)
git switch main
git pull --ff-only origin main

# 2. Install/update dependencies including PDF build tools
.\.venv\Scripts\python.exe -m pip install -e ".[dev,docs]"

# 3. Verify all 41 tests pass
.\.venv\Scripts\pytest.exe -v

# 4. Launch the 100% live Balatro CRT demo for the presentation video
.\.venv\Scripts\python.exe tools/live_demo.py

# 5. (Optional) Rebuild figures & 4-page IEEE PDF from frozen CSV
.\.venv\Scripts\python.exe tools/plot_final_figures.py --input docs/hybrid-stealth-final-conditions.csv --output results/phase10-final-figures
.\.venv\Scripts\python.exe tools/build_case_study.py --final-table docs/hybrid-stealth-final-conditions.csv --figures-dir results/phase10-final-figures --output output/pdf/CS215_Blackjack_PWCRT_Case_Study_Final.pdf
```

---

## 6. Pre-Submission Checklist (Target: Dec 10, 6:00 PM PHT)

- [ ] Commit and push the final polish changes to `origin/main` (verify `git status` is clean).
- [ ] Record the Phase 11 presentation + live `tools/live_demo.py` / `pytest` walkthrough video (Bon + Mac).
- [ ] Upload `CS215_Blackjack_PWCRT_Case_Study_Final.pdf`, `CS215_Blackjack_PWCRT_Submission_Bundle.zip`, and the video to the Google Drive submission folder.
- [ ] Verify all Drive share permissions and submit before 11:59 PM PHT on December 10, 2026.
