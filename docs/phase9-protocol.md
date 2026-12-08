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

## Checkpoint result

**REVISE under the frozen release rule.** At revision `2236e35`,
the 250-batch calibration produced 3,000 paired rows across 12 conditions
in 184.4 seconds. Observed false-alarm rates ranged from 2.0–6.4% for
Binary CRT and 5.6–9.6% for PW-CRT. The PW-CRT Basic Strategy cell at
N = 100 flagged 24 of 250 sessions (9.6%). Its one-sided exact
p-value of 0.0018673 crossed the prespecified cutoff of 0.05/24.

A reference replay rebuilt the peek-conditioned rank counts and
directly summed scores for that cell. All 250 p-values matched. A
separate development-only replication with seed 907304 flagged 11 of
250 (4.4%) in the same cell. None of its 24 cells crossed the adjusted
cutoff. The elevated rate did not replicate. The diagnostic was separate
from the frozen release and does not replace the original result.

The final CLI rejected the calibration and created no held-out output
directory. The final seed remains untouched. The 16-test suite passed
and final-settings smoke output contained all 104 expected rows. A
development replay against Phase 8 produced identical exact EV tables
and identical paired rows at B = 1,999 after the EV optimization.

## Confirmatory development calibration

The prior 250-batch primary check returned REVISE. Its diagnostic
replication did not reproduce the elevated false-alarm rate. Use one
larger, independent development check to assess whether that inflation
persists. Freeze the following before generating any of its data.

- Generate 750 complete independent batches with seed `907306`. Use
  all three honest policies, lengths 25, 50, 100, and 200, and 1,999
  resamples. Expect 9,000 paired rows and 24 method-by-condition checks.
- Keep the 0.05 flagging cutoff, rank weights, finite-resample p-value,
  Basic Strategy fallback, and existing upper-tail exact binomial tests.
  Report flag counts, rates, and pointwise 95% Wilson intervals. A check
  detects inflation if its one-sided p-value is at most `0.05/24`.
- Report all 24 checks after the full run. A failure adds independent
  evidence of a calibration issue. No failures mean this independent
  check found no inflation at the adjusted level. They do not establish
  exact 5% false-alarm rates or erase the primary result. Keep the
  primary, diagnostic, and confirmatory runs separate.
- The output is development evidence only. Its distinct run mode is
  ineligible for the existing final-run release check. Any change to the
  release rule must explicitly address both the original and subsequent
  results before opening held-out seed `907303`.

```powershell
.\.venv\Scripts\python.exe -m src.pipeline --confirm-calibration --workers 8 --output results/phase9-confirm-calibration
```

### Confirmatory result

Revision `55f47e9` produced 9,000 paired rows, 12 conditions, and 24
verified checks in 464.6 seconds. No cell crossed the adjusted cutoff
of 0.05/24, equivalent to 57 flags in 750 sessions. Binary CRT observed
rates ranged from 2.00% to 4.93%, and PW-CRT rates ranged from 5.20% to
6.00%.

The originally flagged PW-CRT Basic Strategy cell at N = 100 registered
44/750 flags (5.87%, pointwise 95% Wilson interval 4.40% to 7.78%).
This compares with 24/250 (9.60%) in the primary run and 11/250 (4.40%)
in the separate diagnostic replication. The original elevation did
not recur in either follow-up. The observed rate differences still
matter when interpreting detection at the fixed alpha.

The original final-run gate remains unchanged and rejects the
confirmatory output as a release artifact. The team must decide
whether to use this one-time confirmatory result to release a
fixed-alpha held-out comparison, retaining the primary failure in the
study record. The held-out benchmark has not run.

### Joint release decision and held-out benchmark

Vhon Raven Dingal and Markrey Shimizu jointly authorized a one-time release of
held-out seed `907303` at fixed `alpha = 0.05`, retaining the original
`907301` (`24/250`) REVISE checkpoint transparently in the study record.
Following the `907306` 750-batch confirmation (`0/24` Bonferroni
crossings) and the `2151301` 250-batch multi-scorer calibration (`GO`,
`0/60` crossings across all five methods), the complete held-out
benchmark (`500` batches, `B = 1,999`, `34,000` paired session rows
across `68` conditions) was executed under `src.hybrid_stealth_experiment`
and verified in [the hybrid-stealth report](hybrid-stealth-experiment.md)
and [the complete final condition table](hybrid-stealth-final-conditions.csv).
