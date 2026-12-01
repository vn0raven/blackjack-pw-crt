# Payoff-Weighted Conditional Randomization for Auditing Simulated Blackjack Decisions

Bon Dingal and Mac Shimizu

BS Computer Science, University of Southeastern Philippines | CS 215

**Research draft | Pilot and calibration evidence only**

**Abstract—** Public card information can legitimately influence blackjack decisions, complicating audits for hidden-card access. We compare two statistics inside the conditional randomization test (CRT): a constructed binary score for choosing the higher expected-value action and a signed payoff-weighted margin. Both tests receive identical sessions, exact expected values, and conditional hole-card draws. In a 5,200-row pilot, the payoff-weighted test flagged 40% versus 31% for the binary test at 10% targeted access and 100 decisions, but flagged 89% versus 97% at 25% targeted access at the same length. Independent calibration produced conflicting results, and the frozen release rule blocked the held-out evaluation. The available evidence supports a regime-dependent comparison and leaves the improvement hypothesis unresolved.

**Index Terms—** Blackjack, conditional randomization test, expected value, power, hidden information.

## I. Introduction

An audit based only on whether a player makes unusually good decisions can confuse legitimate public-information play with hidden-card access. A card counter can infer how the remaining deck differs from a fresh deck. The question is whether the initial Hit or Stand still depends on the actual dealer hole rank after conditioning on the information available to the player. We study a simulated, known-deck setting so that a conditional null strategy can be evaluated under controlled rules.

## II. Objectives

The general objective is to determine whether payoff weighting increases detection at comparable honest-player false-alarm rates. The specific objectives are to implement a fair binary-score comparison, explain which information the binary score discards, implement signed payoff weighting, characterize computation time and memory, and compare both scores on paired honest and hidden-card sessions.

## III. Pre-existing algorithms

The conditional randomization test of Candès et al. [1] holds the other variables fixed and draws replacements from the tested variable's conditional distribution. Applied here, the tested variable is the actual hole rank H, the response is the recorded decision A, and the conditioning state X comprises the visible rank counts, the two player cards, and the dealer upcard. The null is conditional independence of A and H given X. The observed score is compared against the same statistic computed on conditional draws.

Berrett et al. [2] use conditional weighting in a related permutation test and study validity when the conditional law is approximate. This case study uses CRT sampling from the known deck law. Katsevich and Ramdas [3] show why statistic choice can affect CRT power. Their result does not establish that our payoff statistic is optimal. Mazrooei et al. [4] study automated collusion detection in sequential games through a separate method evaluated in poker.

## IV. Scope and limitations

Each audited action comes from a freshly shuffled 52-card deck. A random prefix of 0 to 25 cards is public. The simulator skips player and dealer naturals. Under American peek, continued play rules out an Ace hole card behind a ten-value upcard and a ten-value hole card behind an Ace. Only the initial Hit or Stand is audited. After Hit, the player hits below 17. The dealer stands on all 17s. Each hand settles at +1, 0, or -1 unit. Splitting, doubling, surrender, insurance, variable betting, and continuous shoes are outside the model.

The simulator uses scripted policies and independent deals. Hidden-card access that leaves an action unchanged contributes little or no distinct decision signal. The test depends on modeling the exact peek-conditioned hole-card distribution. A flag is evidence of unusual alignment under the null model and can support review in this simulation.

## V. Analysis of the current approach

The study constructs a Binary-Score CRT baseline. It gives the chosen action one point when its conditional expected value is within 10<sup>-9</sup> of the larger action value, and zero otherwise. It is transparent and bounded, but counts a nearly tied best move the same as a substantially better move. Ties also make the null score more discrete and can lead to conservative p-values. Payoff weighting restores information about decision magnitude. Large margins may also increase score variability on hands where the player used only public information, so the effect on detection is an empirical question.

## VI. Methodology

**Exact EV and scores.** For each public state and legal candidate hole rank h, remove one card of that rank from the unseen multiset. Compute Q(a | X, h) by enumerating rank-weighted draws under the fixed continuation policies and memoizing equivalent states. Public EV averages conditional EV over the legal ranks. The proposed score is Q(chosen | X, h) minus Q(other | X, h), in initial-wager units. Exactly tied EVs have zero margin.

**Paired CRT procedure.** (1) Precompute Hit and Stand values for every legal rank. (2) Compute both observed session totals using the actual hole ranks. (3) Hold X and the action fixed. For each of B resamples, independently draw one hypothetical rank per hand in proportion to remaining legal counts, then sum both scores on that same draw. (4) For each score, compute p = (1 + number of resampled totals at least as large as the observed total) / (B + 1). Flag at p ≤ 0.05. The implementation centers per hand and allows a small floating-point tolerance when comparing totals.

**Policies and evaluation grid.** The honest policies are Basic Strategy, Hi-Lo, and Exact Composition. The fourth policy chooses the higher conditional EV on leak hands and otherwise uses Basic Strategy. Uniform access is random. Targeted access uses the expected gain from knowing H before selecting an action, with quantile thresholds frozen on development deals. The pilot used 100 batches per condition, B = 499, four lengths (25, 50, 100, 200), and five nominal leak rates (0%, 10%, 25%, 50%, 100%). Shorter sessions reuse prefixes, so comparisons across lengths share batch IDs. Both regimes coincide at 100% access.

**Complexity.** Let N be the session length, R the number of rank buckets, B the number of resamples, and U the number of cached EV subproblems reached within a batch. An EV state can branch on up to R ranks. Allowing O(R) work to construct or hash a count tuple, a conservative bound is O(R²(U + NR)) time and O(RU + NR) cache and table space. With the fixed ten-rank encoding, growth is driven by the number of reached states. Cached score construction is O(NR). Conditional sampling uses O(NR + NB log R) time with cumulative rank weights and binary search. The paired score evaluations take O(NB) time and the vectorized implementation uses O(NR + NB) space. Both scores use the same asymptotic CRT cost. Measurements below are separate stage timings, not isolated comparisons of scorer speed.

## VII. Results and discussion

**Exploratory pilot.** The pilot produced 5,200 paired rows across 52 conditions. Across the 12 honest-bot and session-length combinations, Binary CRT falsely flagged 2% to 10% and PW-CRT flagged 5% to 11%. Table I shows examples in both directions. Intervals are pointwise percentiles from 5,000 paired bootstrap draws over independent batches. At 25% uniform access, Binary CRT first reached 80% at N = 200, while PW-CRT did not reach 80% at a tested length. Both reached 80% at N = 100 in the 25% targeted condition. The complete condition table and figures accompany the analysis.

@table

**Computational profile.** On Windows and Python 3.12.10, the six-worker pilot took 254.8 seconds. Median per-batch stage time was 14.41 seconds for EV and 0.29 seconds for CRT. The CRT stage used 0.011 worker seconds per 1,000 resamples evaluated by both scores. Maximum sampled per-worker resident memory was 287.7 MiB during EV and 267.2 MiB during CRT. These samples include the resident memory already present when a stage starts.

**Development calibration.** The primary 250-batch run at B = 1,999 produced 24/250 PW-CRT flags (9.6%) under Basic Strategy at N = 100. The exact upper-tail p-value of 0.001867 crossed the prespecified Bonferroni threshold 0.05/24. All 250 p-values reproduced in a direct replay. An independent development replication gave 11/250 flags (4.4%) in the same condition; none of its checks crossed the threshold. The original REVISE decision remained in force and the held-out benchmark stayed unopened.

## VIII. Conclusion

The proposed statistic preserves payoff magnitude and changes detection behavior. The pilot showed a gain in one low-leak targeted comparison and losses in others at higher leak rates. With mixed performance and an unresolved calibration release, the results do not establish a general detection improvement at comparable false-alarm rates. Held-out detection, final confidence intervals, and final sample-efficiency estimates remain pending.

## References

[1] E. Candès, Y. Fan, L. Janson, and J. Lv, “Panning for gold: ‘Model-X’ knockoffs for high dimensional controlled variable selection,” <i>J. Roy. Stat. Soc. B</i>, vol. 80, no. 3, pp. 551–577, 2018, doi: 10.1111/rssb.12265.

[2] T. B. Berrett, Y. Wang, R. F. Barber, and R. J. Samworth, “The conditional permutation test for independence while controlling for confounders,” <i>J. Roy. Stat. Soc. B</i>, vol. 82, no. 1, pp. 175–197, 2020, doi: 10.1111/rssb.12340.

[3] E. Katsevich and A. Ramdas, “On the power of conditional independence testing under model-X,” <i>Electron. J. Stat.</i>, vol. 16, no. 2, pp. 6348–6394, 2022, doi: 10.1214/22-EJS2085.

[4] P. Mazrooei, C. Archibald, and M. Bowling, “Automating collusion detection in sequential games,” in <i>Proc. 27th AAAI Conf. Artif. Intell.</i>, 2013. Available: https://ojs.aaai.org/index.php/AAAI/article/view/8674
