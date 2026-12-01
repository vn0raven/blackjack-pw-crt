# Does filtering hands improve payoff-weighted detection?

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
