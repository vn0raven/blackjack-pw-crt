# Phase 10 CLI demo and speaker cues

Run from the repository root in PowerShell with the project environment installed. Use the recorded exploratory pilot as the demo input. Benchmark outputs live under `results/` and are kept separate from source commits.

```powershell
.\.venv\Scripts\python.exe -m src.pipeline --smoke --workers 2 --output results/phase10-demo-smoke
.\.venv\Scripts\python.exe -m src.analysis --run results/phase8-pilot --output results/phase10-demo
$demoRow = Import-Csv results/phase8-pilot/paired_sessions.csv |
    Where-Object { $_.batch -eq 0 -and $_.N -eq 100 -and $_.regime -eq 'uniform' -and $_.nominal_rate -eq '0.5' }
$demoRow | Select-Object batch,N,B,hole_accesses,changes_from_fallback,binary_p,pw_p,binary_flag,pw_flag | Format-List
```

Use fresh output directories on repeat runs. The live smoke completes 52 paired rows across 26 conditions. For the recorded pilot example, expect batch 0, 100 audited decisions, 499 resamples, 58 hole-card accesses, and 12 changed actions. Binary CRT and PW-CRT return p-values of 0.002 and 0.040, respectively. Both flag this simulated session at the 0.05 cutoff.

**Bon** introduces the detection problem, shows the binary scorer, and explains how peek conditioning changes the legal resampling ranks. Run the command and identify the shared session, action sequence, and resamples behind the two p-values.

**Mac** shows the signed payoff-margin scorer and opens the detection and paired-difference figures. Explain the 10% targeted result alongside a condition where weighting performed worse. Close with the calibration release decision and the difference between a pilot result and evidence from the held-out benchmark.
