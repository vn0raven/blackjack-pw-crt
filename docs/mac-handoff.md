# CS 215 handoff for Mac Shimizu

**December 2, 2026 · Bon Dingal and Mac Shimizu · University of Southeastern Philippines**

Mac, this branch includes the primary study and the completed three-scorer development experiment. **Filtering improved detection over original PW-CRT in 20 of 24 partial-leak conditions. Binary CRT still detected more sessions than the filtered score in 14 of those 24.** The open Phase 9 decision for you and Bon is whether the confirmatory honest-player calibration justifies releasing the primary two-scorer benchmark at the existing 5% cutoff. The original release rule returned REVISE. Held-out seed `907303` is untouched.

## What changed since the main-branch handoff

The third scorer gives a hand zero weight when every legal hole rank strictly favors the same action. Otherwise it keeps the original signed payoff margin, including hands with near-ties. All three methods used the same sessions, expected-value tables and simulated hole ranks. The protocol and implementation were committed at `ca9a6ed` before collecting data. Commit `02603ba` records the results. [Scorer implementation](../src/payoff_filter_experiment.py) · [Experiment protocol and findings](payoff-filter-experiment.md)

Each row below covers 250 sessions of 100 decisions. The honest Basic Strategy row shows the false-alarm rate for Bot 4’s fallback policy. The last column gives the paired difference in percentage points with its pointwise 95% interval.

| Sessions flagged | Binary | Original PW | Filtered PW | Filtered minus original PW |
| --- | ---: | ---: | ---: | ---: |
| 10% targeted leaks | 26.0% | 24.4% | 31.2% | +6.8 [+1.6, +12.0] |
| 25% uniform leaks | 52.8% | 29.6% | 39.2% | +9.6 [+4.4, +14.8] |
| Honest Basic Strategy | 4.8% | 3.6% | 5.2% | +1.6 [−0.8, +4.4] |

**For the paper.** Describe the filter as an exploratory refinement. It improved on original PW in both examples, and Binary led by 13.6 points in the uniform example. Across all 12 honest conditions, false-alarm rates spanned 1.6–4.8% for Binary, 3.2–6.0% for original PW and 2.8–6.4% for filtered PW. A general advantage at comparable false-alarm rates remains unproven. The 52 conditions share batches, so the win counts are descriptive. [All 52 conditions](payoff-filter-conditions.csv)

**Mac’s next review.** Start with the two leak rows above and their honest control. The committed table contains both paired comparisons for every condition, so you can review it immediately after pulling. Record the filter findings separately in the draft’s development results. Decide the release of the primary benchmark with Bon using the calibration evidence below.

## What you will find on main

| Phase | State | Where to look |
| --- | --- | --- |
| 1–3 · Specification and environment | Game rules and experiment grid are frozen. Instructor acceptance of the constructed Binary-Score CRT baseline still needs confirmation in the project record. | [Frozen configuration](../configs/experiment_config.json) |
| 4–7 · Core algorithms | A fresh deck for each audited decision, American peek conditioning, exact conditional and public EV, three honest policies, and a simulated hidden-card policy. Both CRTs score identical sessions and resampled hole ranks. | [Simulator](../src/simulator.py), [EV engine](../src/ev_engine.py), [bots](../src/bots.py), [CRT](../src/crt.py), [validation gates](../tests/test_validation_gates.py) |
| 8 · Pilot | 100 sessions per condition, 499 resamples, 52 conditions and 5,200 paired rows. Results varied by leak rate. | [Pilot checkpoint](../README.md#pilot-checkpoint) |
| 9 · Calibration and final benchmark | Primary calibration, diagnostic replication, and confirmatory calibration are documented. The planned final run has 500 sessions per condition, 1,999 resamples and 26,000 paired rows. Release is pending. | [Protocol and all three outcomes](phase9-protocol.md), [runner](../src/pipeline.py) |
| 10 · Analysis and report | Working CLI for tables, paired bootstrap intervals, sample efficiency, profiling and figures. The IEEE-style paper draft covers the pilot and earlier calibration. Its next revision should incorporate the larger confirmation. | [Analysis](../src/analysis.py), [case study draft](phase10-case-study.md), [CLI demo and speaker cues](phase10-demo.md) |
| 11 · Presentation and submission | Both authors still need to record the demo, verify the Drive package and submit. Target December 10 at 6:00 PM PHT. Official deadline 11:59 PM PHT. | [Demo and speaking roles](phase10-demo.md) |

## Evidence for the release discussion

The study asks whether weighting a decision by its expected payoff improves detection at comparable honest-player false-alarm rates. The following results describe honest Basic Strategy sessions with 100 decisions, the cell that triggered the original review.

| Development run | Seed | PW-CRT sessions flagged | Outcome across all 24 checks |
| --- | --- | --- | --- |
| Original release calibration | `907301` | 24/250 (9.60%) | One check crossed the adjusted cutoff. A direct replay reproduced all 250 p-values in that cell. |
| Diagnostic replication | `907304` | 11/250 (4.40%) | Zero crossings. This was an investigation of the original result. |
| Predeclared confirmation | `907306` | 44/750 (5.87%) | Zero crossings across 9,000 paired rows. The pointwise 95% Wilson interval for this cell was 4.40%–7.78%. |

The program flags individual sessions at `p <= 0.05`. The calibration check asks a different question. Across three honest bots, four session lengths and two methods, it tests for excess flags using a one-sided binomial cutoff of `0.05 / 24`. In the confirmation, Binary CRT flagged 2.00–4.93% of honest sessions across conditions and PW-CRT flagged 5.20–6.00%. PW-CRT flagged more often in every matched condition.

The pilot illustrates why both rates matter. At 100 decisions and 10% targeted leaks, PW-CRT flagged 40 of 100 sessions and Binary CRT flagged 31. At 25% targeted leaks and the same length, the counts were 89 and 97. A general detection advantage at comparable false-alarm rates remains an open question.

**Mac’s review with Bon.** Decide whether to retain the original hold or document a one-time release based on the predeclared confirmation. Record the rationale and the original failure before opening the final seed. An approved change would need a tested update to the release check and a matching provenance check in the analysis loader. If released, report false alarms for each method alongside detection differences and paired intervals.

## Update your checkout and verify it in Antigravity

In the linked repository’s PowerShell terminal, run `git status --short --branch` first. If you have local edits or commits, preserve them on your working branch before updating. On a clean checkout, run each command after the previous one succeeds.

```powershell
git fetch origin
git switch codex/mac-payoff-filter-handoff
git pull --ff-only origin codex/mac-payoff-filter-handoff
git log -1 --oneline
```

On a fresh checkout, create the Python environment. Bon verified the integrated code with Python 3.12.10.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

From the repository root, run the tests and a small end-to-end example. Each invocation below uses a fresh results directory so you can repeat the demo.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
$run = Join-Path 'results' ('mac-smoke-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m src.pipeline --smoke --workers 2 --output $run
.\.venv\Scripts\python.exe -m src.analysis --run $run --output (Join-Path $run 'analysis')
```

This experiment branch has 32 passing tests. The smoke commands exercise the primary two-scorer pipeline and produce 52 paired rows across 26 conditions.

To reproduce the **three-scorer** experiment from this branch, use a clean checkout and a fresh output directory. The recorded run used development seed `2151203`, 250 batches and 1,999 resamples. It produced 13,000 paired rows in 52 conditions. A replay of two complete batches matched all 312 p-values checked. The manifest gives the original Python and NumPy versions and the expected raw CSV digest. [Run manifest](payoff-filter-manifest.json)

```powershell
$experiment = Join-Path 'results' ('mac-payoff-filter-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m src.payoff_filter_experiment --workers 8 --output $experiment
Get-FileHash -Algorithm SHA256 (Join-Path $experiment 'paired_sessions.csv')
```

Generated session CSVs, figures and draft PDFs are local artifacts. A fresh clone contains the code, protocol, recorded findings and paper source. To rebuild the pilot figures, first generate the pilot data, then run the Phase 10 analysis commands. For the primary calibration, use the analysis CLI. For the 750-batch confirmation, read the runner’s `calibration.json` directly. [Pilot and analysis commands](../README.md#phase-8-pilot)
