# Phase 10 CLI demo and speaker cues

Run from the repository root in PowerShell with `.venv` activated or invoked directly. Benchmark outputs live under `results/` (gitignored), while final verified tables live in `docs/hybrid-stealth-final-conditions.csv`.

```powershell
# 1. Verify all unit tests and pre-benchmark validation gates
.\.venv\Scripts\python.exe -m pytest -q

# 2. Fast paired smoke run + analysis charts
.\.venv\Scripts\python.exe -m src.pipeline --smoke --workers 2 --output results/phase10-demo-smoke
.\.venv\Scripts\python.exe -m src.analysis --run results/phase10-demo-smoke --output results/phase10-demo-smoke/analysis

# 3. Inspect held-out final results (seed 907303, 500 sessions, B = 1,999)
Import-Csv docs/hybrid-stealth-final-conditions.csv |
    Where-Object { $_.N -eq '100' -and ($_.bot -ne 'hidden_card' -or $_.param -in @('0.1', '0.25', '0.35', '0.5')) } |
    Select-Object N,bot,regime,param,changed_action_rate,binary_pct,pw_pct,filtered_pct,hybrid_pct,hybrid_minus_binary_pp |
    Format-Table -AutoSize

# 4. Regenerate final figures and compile the IEEE PDF
.\.venv\Scripts\python.exe tools/plot_final_figures.py --input docs/hybrid-stealth-final-conditions.csv --output results/phase10-final-figures
.\.venv\Scripts\python.exe tools/build_case_study.py --final-table docs/hybrid-stealth-final-conditions.csv --figures-dir results/phase10-final-figures --output output/pdf/CS215_Blackjack_PWCRT_Case_Study_Final.pdf
```

## Speaking Roles (Phase 11 Presentation Video)

- **Bon:** Introduces the hidden-card detection problem in Blackjack, why raw EV/win-rate flagging falsely accuses honest card counters, American dealer-peek conditioning (`P(H | X)`), the constructed Binary-Score CRT baseline, and the calibration history (`907301` primary spike `24/250`, `907304` diagnostic `11/250`, `907306` 750-batch confirmation `44/750`, and `2151301` 60-check `GO`). Runs the live `pytest` / smoke demo command.
- **Mac:** Explains Original PW-CRT (`Q(A | X, H) - Q(other | X, H)`), the ~35% non-informative dead-hand noise discovery (`Filtered PW-CRT`), the parameter-free Exact Hybrid Omnibus CRT (`max(Z_binary, Z_filtered_pw)` with exact analytical null moments), and `StealthThresholdBot`. Walks through the final `seed = 907303` figures (`fig1_honest_false_alarms`, `fig2_detection_power`, `fig3_paired_differences`) showing honest false alarms near `5%` (`2.0–4.6%` Binary vs `3.0–6.4%` Hybrid), Uniform parity (`56.0%` vs `56.4%`), Targeted gains (`+4.6` to `+12.0 pp`), Stealth gains (`+11.6` to `+15.8 pp` with 2x sample efficiency), and the honest discrete-tie FPR caveat.
