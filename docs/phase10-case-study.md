# Payoff-Weighted and Hybrid Conditional Randomization for Auditing Simulated Blackjack Decisions

Bon Dingal and Mac Shimizu

BS Computer Science, University of Southeastern Philippines | CS 215

**CS 215 Final Case Study | Held-Out Benchmark (500 Sessions, B = 1,999)**

**Abstract—** Public card information can legitimately alter blackjack decisions, complicating statistical audits for hidden-card access. We evaluate scoring functions inside the Conditional Randomization Test (CRT) using a constructed Binary-Score baseline and signed Payoff-Weighted CRT (PW-CRT), followed by two strictly algorithmic, non-ML refinements motivated by exploratory testing: public-only dead-hand filtering (Filtered PW-CRT) and an Exact Hybrid Omnibus CRT (`max(Z_binary, Z_filtered_pw)`) computed from analytical null moments inside the shared resample matrix. Across 34,000 paired rows on held-out seed `907303` (500 sessions per condition, `B = 1,999`, `alpha = 0.05`), all honest bots—including Hi-Lo and Exact Composition counters—remained calibrated near nominal (`2.0%–4.6%` Binary; `3.0%–6.4%` Exact Hybrid). Original PW-CRT gained `+4.4 pp` at `N = 25, 10%` targeted leaks but trailed Binary by up to `20.8 pp` under uniform leaks due to variance from the ~35% of hands whose optimal move never depends on the hole card. Filtered PW-CRT improved over Original PW-CRT across partial leaks, and Exact Hybrid CRT eliminated the uniform-leak deficit (`56.0%` vs. `56.4%` at `N = 100, 25%` uniform) while outperforming Binary CRT by `+4.6` to `+12.0 pp` on targeted leaks and `+11.6` to `+15.8 pp` on an economically rational stealth adversary (`StealthThresholdBot`), cutting sample size required for 80% detection in half.

**Index Terms—** Blackjack, conditional randomization test, expected value, statistical power, hidden information.

## I. Introduction

Auditing sequential card games solely by win rate or move quality conflates legitimate public-information skill with hidden-card cheating. A card counter tracks visible discards and adjusts Hit or Stand thresholds without observing the dealer's face-down card. The formal audit question is conditional: given everything publicly observable `X`, does the player's initial decision `A` still depend on the true hidden hole rank `H`? We construct an independent-hand simulated 52-card blackjack environment with exact conditional distributions `P(H | X)` so that honest policies and controlled hidden-card adversaries can be evaluated cleanly under identical deals and Monte Carlo resamples.

## II. Objectives

The primary objective is to determine whether weighting decisions by exact expected-payoff margins inside a Conditional Randomization Test improves detection of hidden-card-dependent play over a binary-match baseline while maintaining calibrated honest-player false-alarm rates. Specific objectives are to: (1) construct a fair Binary-Score CRT baseline under identical sessions, exact EV tables, and resamples; (2) diagnose why binary quantization discards magnitude while linear payoff weighting injects non-informative hand noise; (3) implement public-only dead-hand filtering and Exact Hybrid Omnibus CRT without machine learning; (4) characterize asymptotic complexity, runtime, and memory; and (5) validate honest false alarms and detection power across uniform, targeted, and stealth adversaries on held-out seed `907303`.

## III. Pre-Existing Algorithms

The Conditional Randomization Test (CRT) of Candès et al. [1] holds conditioning covariates `X` and response `A` fixed while drawing counterfactual replacements `H_tilde ~ P(H | X)` to test conditional independence `A _|_ H | X`. Because an honest player cannot observe `H`, `H` and `H_tilde` are exchangeable given `(X, A)`, guaranteeing valid Type-I error control for arbitrarily complex honest card-counting strategies. Berrett et al. [2] extend conditional randomization to weighted permutation testing under approximate conditional laws, whereas our known-deck setting evaluates exact peek-conditioned laws. Katsevich and Ramdas [3] analyze how test-statistic choice governs CRT power; our work applies this principle empirically by comparing binary, payoff-weighted, filtered, and exact hybrid statistics within the same CRT resampling engine. Mazrooei et al. [4] address automated collusion detection in sequential poker through a separate game-specific framework.

## IV. Scope and Limitations

Each audited decision is dealt from a freshly shuffled 52-card deck after revealing a uniform random prefix of `0` to `25` public discard cards. All dealer upcards (`2` through `Ace`) are included under American dealer-peek rules: player and dealer natural blackjacks end automatically and are excluded, and continued hands zero out impossible hole ranks (`Ace` under `10`, `10`-value under `Ace`) before renormalizing `P(H | X)`. Initial actions are restricted to `hit` or `stand`, followed by fixed `hit < 17` player continuation, S17 dealer play (dealer stands on all `17`s), and fixed `1`-unit stakes (`+1`, `0`, `-1`). Splitting, doubling down, surrender, insurance, variable betting, and continuous multi-hand shoes lie outside the model.

Scripted bots simplify adaptive human play, and independent revealed-prefix hands omit cross-hand shoe correlation while preserving exact CRT exchangeability. Hidden-card access that leaves the chosen action identical to the honest fallback produces no decision signal. Crucially, a flagged session (`p <= 0.05`) indicates statistical dependence under the specified null model and warrants security review rather than constituting legal or real-world proof of cheating.

## V. Analysis of the Current Approach

Our constructed Binary-Score CRT assigns `1` if `Q(A | X, H) >= max_a Q(a | X, H) - 10^-9`, and `0` otherwise. Bounding every hand to `{0, 1}` provides natural variance protection on non-leak hands, but throws away payoff magnitude: a borderline `0.01`-unit flip counts identically to a decisive `0.60`-unit flip. Furthermore, summing discrete integers causes frequent ties `T_b = T_real` during resampling, making Binary CRT conservative (`2.0%–4.6%` honest false alarms rather than `5.0%`).

Conversely, Original PW-CRT scores each hand by the signed payoff margin `w = Q(A | X, H) - Q(other | X, H)`. While this retains stake magnitude and eliminates discrete tie collapse, roughly `35%` of eligible blackjack hands have the exact same optimal action for every peek-legal hole rank (e.g., Hard 20 vs. 6). On those non-informative ("dead") hands, neither honest players nor cheaters ever change their action, yet `w` still fluctuates with `H` and adds pure null variance. Even on informative hands, high-margin honest decisions create larger variance than Binary's `{0, 1}` cap, motivating both public dead-hand filtering and an exact omnibus combination.

## VI. Methodology

**Exact EV Engine.** For each public state `X` and peek-legal hole rank `h`, one card of rank `h` is removed from the unseen multiset and `Q(a | X, h)` is computed exactly by dynamic programming over `(total, is_soft, remaining_counts)` with multiset memoization (`O(1)` lookup on cached states). Public EV averages `Q(a | X, h)` over `P(H = h | X)`.

**Evaluated CRT Statistics.** All scorers operate on identical sessions, EV tables, and `(N, B)` resampled hole-rank matrices (`p = (1 + #{b : T_b >= T_real}) / (B + 1)`, flagged at `p <= 0.05`): (1) **Binary CRT** (`0/1` optimal match); (2) **Original PW-CRT** (`Q(A | X, H) - Q(other | X, H)`); (3) **Filtered PW-CRT**, which applies a strictly public mask setting hand `i` to `0` across all ranks whenever `min_h (Q(hit | X, h) - Q(stand | X, h)) > 10^-9` or `max_h (...) < -10^-9` (`65.0%` of hands retained at `N = 200`); (4) **Normalized PW-CRT**, standardizing each retained hand by its exact null mean and std; and (5) **Exact Hybrid CRT**, which computes exact analytical session null moments `(mu, sigma)` directly from `(X, A)` and `P(H | X)` and evaluates `T = max(Z_binary, Z_filtered_pw)` on the observed session and every resample `b = 1..B`. Because standardization and `max` depend only on `(X, A)` and identical resamples, Exact Hybrid CRT requires zero machine learning or tuned parameters and preserves finite-sample validity.

**Bots and Adversarial Regimes.** Three strictly isolated honest bots—`Basic Strategy`, `Hi-Lo Counter` (Illustrious-18 Hit/Stand deviations), and `Exact Composition` (Public EV maximization)—verify false-alarm calibration. Two adversarial policies use `Basic Strategy` fallback: `HiddenCardBot` under `Uniform` random leaks and `High-Impact Targeted` leaks (selecting `VOI(X) >= tau(r)` using thresholds frozen on disjoint dev seed `20260601`, `2,000` hands) across leak rates `{0%, 10%, 25%, 50%, 100%}`; and `StealthThresholdBot`, an economically rational cheater that deviates only when realized EV gain `Q(best | X, H) - Q(honest | X, H) >= delta` for `delta in {0.15, 0.25, 0.35, 0.50}`.

**Complexity.** With `R = 10` rank buckets, session length `N`, resamples `B`, and `U` reached DP subproblems, exact EV precomputation takes `O(R^2 (U + NR))` time and `O(RU + NR)` space. Conditional resampling uses `O(NR + NB log R)` time via cumulative distribution binary search. Evaluating all paired CRT scorers shares `O(NR + NB)` vectorized matrix operations (`O(0)` extra asymptotic cost over Binary CRT).

## VII. Results and Discussion

**Pilot, Calibration History, and Release Authorization.** An exploratory pilot (`seed 821608`, `100` sessions/condition, `B = 499`, `5,200` rows in `254.8 s`) revealed regime-dependent performance (`40%` vs. `31%` at `10%` targeted `N = 100`, `89%` vs. `97%` at `25%` targeted `N = 100`) and triggered a calibration review. Primary 250-batch calibration (`seed 907301`, `B = 1,999`, `184.4 s`) flagged `24/250` (`9.60%`, exact `p = 0.001867 <= 0.05/24`) in Basic Strategy PW-CRT at `N = 100`, returning `REVISE`; an independent replay reproduced all 250 p-values identically. Follow-up checks—a `250`-batch diagnostic (`seed 907304`, `11/250 = 4.40%`, `0/24` crossings) and a predeclared `750`-batch confirmation (`seed 907306`, `9,000` rows in `464.6 s`, `44/750 = 5.87%`, 95% Wilson CI `4.40%–7.78%`, `0/24` crossings)—showed the elevation did not persist. After adding public-only Filtered PW-CRT (`250`-batch dev run, `seed 2151203`, `148.3 s`, beating Original PW in `20/24` partial-leak cells) and Exact Hybrid CRT, a `250`-batch five-method calibration (`seed 2151301`, `B = 1,999`) returned `GO` with `0/60` Bonferroni crossings (`hybrid` `3.6%–6.4%`). Retaining the `907301` failure transparently in the study record, we authorized the one-time held-out run on untouched `seed 907303` (`500` sessions/condition, `B = 1,999`, `34,000` paired rows across `68` conditions in `498.53 s` on 12 workers).

@table_honest

@fig1

**Honest Calibration (Table I, Fig. 1).** Across all 12 honest-bot cells (`500` sessions each), empirical false-alarm rates remained well-controlled: `2.0%–4.6%` for Binary CRT, `2.8%–5.6%` for Original PW-CRT, `3.4%–5.8%` for Filtered PW-CRT, and `3.0%–6.4%` (`4.0%–5.2%` at `N = 100`) for Exact Hybrid CRT. Neither Hi-Lo counting nor Exact Composition maximization inflated false alarms. As predicted, Binary CRT's discrete tie structure keeps its null rate slightly below `5%`, whereas continuous Filtered and Hybrid scores use the full `5%` nominal budget (`+0.4` to `+2.2 pp` higher honest flag rate).

@table_detection

@fig2

@fig3

**Detection Power & Paired Comparisons (Tables II–III, Figs. 2–3).** Under Uniform leaks, Original PW-CRT lagged Binary CRT by up to `20.8 pp` (`58.8%` vs. `79.6%` at `N = 50, 50%` uniform). Removing non-informative hands (Filtered PW-CRT) recovered `+9.6 pp` at `N = 100, 25%` uniform (`46.2%` vs. `36.6%`), and Exact Hybrid CRT closed the uniform gap completely (`56.0%` vs. `56.4%` at `N = 100, 25%`; `79.6%` vs. `79.6%` at `N = 50, 50%`). On High-Impact Targeted leaks, Exact Hybrid outperformed Binary across partial leaks by `+4.6` to `+12.0 pp` (`49.2%` vs. `37.2%` at `N = 25, 25%`, 95% CI `[+8.6, +15.4]`; `35.8%` vs. `29.2%` at `N = 100, 10%`, CI `[+3.8, +9.6]`). Against `StealthThresholdBot`, gains were largest: at `N = 25, delta = 0.25` (`11.5%` changed moves), Filtered PW reached `64.4%` (`+21.4 pp`) and Hybrid reached `58.6%` (`+15.6 pp`, CI `[+11.8, +19.4]`) versus Binary's `43.0%`; at `N = 200, delta = 0.50` (only `3.0%` changed moves), Filtered reached `50.2%` and Hybrid reached `47.0%` (`+12.6 pp`) versus Binary's `34.4%`.

@table_efficiency

**Sample Efficiency & Computational Profile (Table III).** Both Filtered PW-CRT and Exact Hybrid CRT cut the minimum tested session length required for `>= 80%` detection in half across `delta in {0.15, 0.25, 0.35}` (`25` vs. `50`, `50` vs. `100`, and `100` vs. `200`). All 500-session held-out batches completed in `498.53 s` using 12 workers; pilot stage profiling confirmed EV DP dominates runtime (`14.41 s` median per batch, `287.7 MiB` max working set) while vectorized multi-scorer CRT evaluation requires only `0.29 s` median per batch (`0.011` worker-seconds per 1,000 resamples). Interpreting power gains transparently, `~1–2 pp` of Hybrid's raw edge over Binary reflects Binary's discrete-tie conservatism, whereas the `+12` to `+21 pp` stealth gains and `2x` sample efficiency stem directly from payoff-magnitude sensitivity.

## VIII. Conclusion

Payoff weighting alone does not uniformly beat Binary CRT because non-informative hands and honest-hand margin variance dilute random-leak power. However, two strictly algorithmic refinements—zeroing public dead hands (Filtered PW-CRT) and taking `max(Z_binary, Z_filtered_pw)` with exact analytical null moments inside the shared resample matrix (Exact Hybrid CRT)—resolve that trade-off at zero extra asymptotic cost and zero machine learning. On held-out seed `907303`, Exact Hybrid CRT preserves honest card-counter protection near nominal `alpha = 0.05`, matches Binary CRT on uniform leaks, improves targeted detection by `+4.6` to `+12.0 pp`, and outperforms Binary CRT by up to `+15.8 pp` (`2x` sample efficiency) against stealthy EV-threshold adversaries. Future work includes extending the DP engine to multi-deck continuous shoes, doubling/splitting rules, and sublinear payoff transforms for camouflage-resistant auditing.

## References

[1] E. Candès, Y. Fan, L. Janson, and J. Lv, “Panning for gold: ‘Model-X’ knockoffs for high dimensional controlled variable selection,” <i>J. Roy. Stat. Soc. B</i>, vol. 80, no. 3, pp. 551–577, 2018, doi: 10.1111/rssb.12265.

[2] T. B. Berrett, Y. Wang, R. F. Barber, and R. J. Samworth, “The conditional permutation test for independence while controlling for confounders,” <i>J. Roy. Stat. Soc. B</i>, vol. 82, no. 1, pp. 175–197, 2020, doi: 10.1111/rssb.12340.

[3] E. Katsevich and A. Ramdas, “On the power of conditional independence testing under model-X,” <i>Electron. J. Stat.</i>, vol. 16, no. 2, pp. 6348–6394, 2022, doi: 10.1214/22-EJS2085.

[4] P. Mazrooei, C. Archibald, and M. Bowling, “Automating collusion detection in sequential games,” in <i>Proc. 27th AAAI Conf. Artif. Intell.</i>, 2013. Available: https://ojs.aaai.org/index.php/AAAI/article/view/8674
