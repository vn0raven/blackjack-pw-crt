# Does filtering hands improve payoff-weighted detection?

**Development result.** The filtered score detected more simulated hidden-card sessions than original PW-CRT in 20 of the 24 conditions with partial leaks (10%, 25% and 50%). It tied in three and detected fewer in one. Against Binary CRT, the filtered score led in seven, tied in three and trailed in 14. The conditions reuse batches, so these counts describe the grid and should not be interpreted as independent trials. [Complete 52-condition table](payoff-filter-conditions.csv)

At 100 decisions per session, the two examples specified before the run gave the following results. Each row represents 250 sessions scored by all three methods. Differences and pointwise 95% paired bootstrap intervals are in percentage points.

| Sessions | Binary | Original PW | Filtered PW | Filtered minus original PW | Filtered minus Binary |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% targeted leaks | 26.0% | 24.4% | 31.2% | +6.8 [+1.6, +12.0] | +5.2 [−0.4, +11.2] |
| 25% uniform leaks | 52.8% | 29.6% | 39.2% | +9.6 [+4.4, +14.8] | −13.6 [−19.6, −7.6] |
| Honest Basic Strategy (Bot 4 fallback) | 4.8% | 3.6% | 5.2% | +1.6 [−0.8, +4.4] | +0.4 [−2.8, +3.6] |

Across the 12 honest bot and length combinations, observed false-alarm rates ranged from 1.6–4.8% for Binary, 3.2–6.0% for original PW and 2.8–6.4% for filtered PW. At N = 100, the filter retained 65.1% of hands. It improved detection over original PW in both examples. The targeted advantage over Binary remains uncertain, and Binary detected more sessions in the uniform example. These observations come from a single development run at a fixed cutoff. Equal false-alarm rates and held-out improvement remain open questions.

The run produced 13,000 paired session rows in 148.3 seconds with eight workers. Independent checks reproduced all 52 summaries and both sets of paired intervals from the raw flags. A replay of batches 0 and 249 matched all 312 p-values across the three scorers, including a direct sum over legal-rank payoffs for the filtered score. The original Phase 9 release decision remains pending. [Generating revision, settings and raw CSV digest](payoff-filter-manifest.json)

## Development protocol

The Binary CRT and original PW-CRT comparison remains the primary study. This experiment tests a third score. It uses a fresh development seed and the same game rules, bots, public leak thresholds, resampler and flagging cutoff as the primary study.

For each public hand, take the Hit-minus-Stand expected payoff at every remaining, peek-legal hole rank. If all margins exceed `1e-9`, or all fall below `-1e-9`, assign that hand a score of zero for every rank. Otherwise keep the original signed payoff for the recorded action. A tie or near-tie retains the hand. The mask depends only on public information, before the scorer looks up either the actual or a resampled hole rank. A session with zero retained hands has p = 1. This adds a linear scan over the existing hand-by-rank EV table and uses the same simulated ranks for all three methods.

- **Workload.** Development seed `2151203`, 250 independent batches, 1,999 resamples and a 5% flagging cutoff. Use all four session lengths, all five leak rates in both regimes, all three honest bots and the Basic Strategy fallback. Expect 13,000 paired rows in 52 conditions. Seed `2151202` was used only for the earlier 1,000-hand feasibility check.
- **Comparison.** Report all three flag rates and filtered minus original PW and filtered minus Binary differences in percentage points. Compute pointwise 95% percentile intervals from 5,000 paired bootstrap samples using seed `2151204`. Resample whole independent batches and use the same indices across conditions. Conditions share hands, and the two 100% endpoints are paired duplicates. The intervals are exploratory.
- **Interpretation.** Read honest flag rates alongside detection at the fixed cutoff. Two examples chosen from the prior pilot for reporting are 100 decisions with 10% targeted leaks and 100 decisions with 25% uniform leaks. Publish the complete grid, including losses and ties. Development results do not authorize opening the held-out seed.

## Reproduce

From a clean checkout with the project dependencies installed, run the commands in PowerShell. Supply a fresh output directory.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.payoff_filter_experiment --workers 8 --output results/payoff-hand-filter
```

The runner checks batch coverage, the p-value grid, shared retained-hand counts and both leak endpoint controls. It writes raw session rows, the condition summary and then the completion manifest. The manifest records the generating commit, seeds and SHA-256 digest of the raw CSV.
