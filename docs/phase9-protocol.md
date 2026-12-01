# Phase 9 release and analysis protocol

Phase 8 reported mixed detection power and some honest flag rates above
the nominal 5% level. The Phase 9 design keeps the rules, scores, thresholds,
and primary Basic Strategy fallback from the pilot.

## Calibration release

Before the held-out run, generate 250 independent development batches
using seed 907301. Evaluate all three honest bots at N = 25, 50, 100, and
200 using 1,999 resamples, across both methods. Each of the 24 cells
reports the flag count, rate, and pointwise 95% Wilson interval. Compare
each count with the upper tail of Binomial(250, 0.05). The release decision
is REVISE if any one-sided exact p-value is at or below 0.05/24.
Otherwise it is GO. Bonferroni remains valid with correlated cells from
shared deals and nested session lengths. A GO means this check did not
find evidence of inflation beyond sampling variation. It cannot establish
that every true flag rate is at most 5%, and has limited power against
modest deviations. Finite resampling and ties can yield conservative
p-values.

The final CLI requires the complete GO calibration from the same clean
revision and matching statistical configuration. If calibration fails,
investigate using development data before generating held-out batches.
Instructor acceptance of the constructed baseline is tracked separately.

## Frozen final workload

- Development smoke seed 907302 and held-out seed 907303 are distinct
  from calibration (907301), the pilot (821608), the pilot smoke, and
  threshold development (20260601).
- Use 500 independent batches, 1,999 resamples, N = 25, 50, 100, and 200,
  the three honest bots, and both Bot 4 regimes at all five frozen leak
  rates. Expect 52 conditions and 26,000 paired session rows.
- Each batch derives independent deal, leak, and CRT streams via
  `SeedSequence([seed, batch]).spawn(3)`. Reuse batch prefixes at
  shorter lengths. Both scorers use the same resampled hole ranks;
  uniform leak conditions share random draws to preserve nesting.
- Keep alpha at 0.05. Record realized hole-card use and action changes.
  Use the frozen public value-of-information thresholds and log them in
  the manifest. Compare rates at their actual realized leak frequencies.

## Outputs and interpretation

Verify the complete grid and the 0% and 100% endpoint controls. Report
honest false-alarm rates and detection by scenario, paired PW-minus-Binary
differences with pointwise 95% bootstrap intervals over independent batch
rows, and the first tested N reaching 80% detection. Comparisons across
different lengths or conditions must preserve their common batch IDs.
Use the whole grid to discuss the payoff-weighting hypothesis and any
calibration differences. Keep exploratory comparisons labeled as such.

Separate EV and CRT time and per-worker resident-memory profiles. The
memory sampler measures worker resident bytes at stage boundaries and
every 10 ms, including already resident memory. A working-set maximum is
an observed sample and may miss shorter peaks.

The output directory saves each finished batch atomically. After an
interruption, repeat the command with `--resume` and the same output,
revision, and options. Treat output as complete only when its manifest
is present, marked complete, and the `INCOMPLETE` marker is absent.
