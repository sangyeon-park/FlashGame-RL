# Right DuckLL PPO court-penalty experiment: logged-metric analysis

2026-10-22. All analysis is read-only; no new training, model changes or evaluation.

Current: `ppo_right_duckll_courtpenalty0130m_fixedenv_randomx_seed4_20261022_105443`.
Baseline: `ppo_right_duckll30m_fixedenv_randomx_seed3_20261022_010514`.
Both: one right learner, fixed per-world DuckLL profile drawn uniformly at creation,
random training ball x, no curriculum, gamma.99, lambda.95, lr.0001,
250 worlds x125 frames, batch31,250, minibatch125, two epochs,30m transitions.
Changed: nonterminal own-court reward cost0->.01 and fresh seed3->4.
Changing seed changes initialization, fixed-world opponent counts and start draws.
This is a single-run observational comparison, not an isolated causal estimate.

## Conclusions

1. All960 PPO rollouts updated the model; no logged numerical instability explains
   the later performance plateau. Checkpoint parameters and optimizer tensors are finite.
2. This run receives much denser immediate reward and more frequent rally terminals
   than baseline; critic relative target fit is also higher in late training.
3. Strong representation collapse is not evident in the sampled diagnostics.
   Compared to baseline, late rank/sign entropy are higher and dormancy is lower,
   but those measurements do not prove preserved learning capacity.
4. Learned behavior improves external match performance substantially in this pair
   of runs, but remains weak beyond selected DuckLL profiles and retains timeouts.
5. After18.75m, continued optimization improves the training reward estimate while
   external match performance fluctuates. This is consistent with an imperfect
   match between training/shaping and evaluation, but logs do not prove a cause.
   The final model's four fewer wins than best do not establish catastrophic forgetting.

## Integrity and update evidence

Both runs have960 recorded values for each PPO loss metric, from31,250 to30m.
Every rollout records two epochs and500 optimizer steps:480,000 total.
Current best18.75m has300,000 AdamW steps for all8 parameter tensors;
final30m has480,000. Baseline final also has480,000.
Current best/final weights and optimizer tensor values are finite.
Initial seeded model hashes reproduce the stored initial hashes for both runs.
Current parameter change L2 from initialization: best36.54, final45.36.
The model did not silently stop updating after best.

All saved TensorBoard scalars are finite, but the runner filters nonfinite scalar
values before logging. Absence of NaNs in logs alone cannot certify every
intermediate computation. The actual PPO gradient clipping path rejects nonfinite
gradients; checkpoint tensor checks provide separate supporting evidence.

## PPO: same-width early/late windows

Early: steps(0,1,562,500], first50 rollouts. Late: steps(28,437,500,30m], last50.
Representation metrics are measured every10rollouts plus first: six early and five
late diagnostic samples, each based on256 recent on-policy observations.

| Current metric | Early mean | Late mean | Interpretation |
|---|---:|---:|---|
| Policy entropy, nats | 2.750 | 1.739 | More selective behavior; not near average entropy0 |
| Approximate KL | .00514 | .00567 | No abrupt aggregate update jump |
| PPO clip fraction | 4.17% | 5.72% | Most ratios remain inside the clipping interval |
| Rollout maximum pre-clip gradient norm, mean | .709 | 2.845 | Increased, but not exploding |
| Clipped value loss | .01851 | .01387 | Lower within this task; not a proficiency score |
| Explained variance | .754 | .631 | Some deterioration in relative critic fit, no collapse |
| Mean estimated value | -.672 | -.168 | Discounted shaped value improves; not match win probability |
| Within-rollout terminal coverage | 65.5% | 21.5% | Later samples rely more on bootstrap for final outcomes |

Maximum observed pre-clip gradient norm in the current run:6.949, below threshold10
in every rollout. Maximum rollout-mean approximate KL:.007142; maximum clip fraction8.50%.
The KL and clip logs average minibatch statistics, not a bound on each minibatch.
Baseline late explained variance:.360, terminal coverage5.28%, value loss.00294.
The lower baseline value loss does not mean a better critic: reward/target scales
and state distributions differ. EV is against the rollout GAE return target and
the old value prediction, not the optimal value or ground-truth full-match return.

## Reward density and rally outcomes

Current training outcomes:65,746 wins,143,439 losses,233timeouts;209,418 ended rallies.
Baseline:13,608 wins,57,056 losses,7,008timeouts;77,672 ended rallies.
These are stochastic training-policy rally outcomes, not greedy15-point match wins.

| Metric | No penalty, seed3 | Cost .01, seed4 |
|---|---:|---:|
| Training rally timeout fraction | 9.02% | .111% |
| Nonzero immediate reward samples | .259% | 29.48% |
| Terminal sample density, first5m | .966% | 1.374% |
| Terminal sample density, last5m | .0913% | .412% |
| Late within-rollout terminal coverage | 5.28% | 21.54% |

Current nonzero rewards are8,635,826 nonterminal own-court costs plus209,418 terminal
rewards. Dense feedback is predominantly court occupancy, not direct attack success.
The final cumulative nonterminal own-court fraction is28.99%; it is an average over
the entire training history, not a final-policy rollout measurement.
Own-court penalty sum=-86,358.26, terminal reward sum=-77,926.
Those counters include unfinished rallies; the logged completed-episode sum excludes
their accumulated costs, so those two totals should not be expected to match exactly.

Mean completed shaped rally return over5m bins improves:
-.951 -> -.818 -> -.733 -> -.652 -> -.611 -> -.537.
It is an undiscounted sum, whereas the critic estimates discounted shaped value.
Returns can be below-1 (minimum-6.34); this is valid because repeated-.01 costs
accumulate. A won rally may also have a negative shaped total after enough own-court
frames. Reward signs therefore cannot be used to reconstruct wins in this run.
Absolute episode-return/value/loss magnitudes must not be compared as equivalent
performance measures across the reward change.

Despite denser shaping, actual terminal events become about3.3x rarer from the
first to last5m. Direct GAE trace weight at100frames is(.99*.95)^100=.002167,
distinct from gamma^100=.366. Long-range credit for eventual points still relies
on the critic. This supports a credit-assignment hypothesis, not a proven failure cause.

## Representations

| Diagnostic | Current early->late | Baseline early->late |
|---|---:|---:|
| Last-hidden srank(.01) | 221.3->213.4 | 219.7->185.2 |
| Layer1 dormant ratio | .293%->.117% | .228%->2.93% |
| Layer2 dormant ratio | 11.62%->16.25% | 11.10%->29.06% |
| Mean unit sign entropy | .717->.640 | .728->.450 |

Rank uses uncentered post-ReLU feature singular values,99% of their sum, capped by
the256-observation diagnostic sample. It is not entropy-based effective rank.
Dormancy uses normalized mean absolute activation with tau0: exact inactivity on
this sample, not permanent death or inactivity under all possible observations.
Sign entropy is binary positive/nonpositive preactivation Shannon entropy in bits.
Observations come from each run's own recent rollout, so the input distributions
also differ. None of these metrics directly measures future adaptation capacity.

Current hidden/output weight L2 norm rises from early mean20.46 to late49.43;
baseline20.52->47.55. Weight growth alone is not evidence of divergence.

## Performance, plateau and evaluation limits

Current26-match wins across3.125m increments and final:
0,0,2,7,8,10,6,4,9,10.
Selection remains macro match win rate, without point score/timeout tie-breakers;
the first10-win checkpoint18.75m remains best after the final10-win evaluation.

|260-match extended evaluation | Best | Final |
|---|---:|---:|
| No penalty |0W260L0timeout |2W3L255timeout |
| Cost.01 |90W134L36timeout |86W127L47timeout |
| Cost.01 win rate |34.62% |33.08% |

Current best/final paired outcomes on the same260 opponent/serve/seed cells:
74both wins,16best-only wins,12final-only wins,158neither wins.
This small net difference and the26-match selection noise do not justify declaring
severe overfitting or forgetting. There is no accompanying sudden KL, entropy,
gradient or representation collapse at18.75m. Training return keeps improving while
match wins plateau: optimizing the training objective is not sufficient to solve
the harder test profiles. Exact behavioral causes need targeted trajectory checks.

Remaining current evaluation timeouts concentrate atL4/L5: best26/36, final35/47.
Current best wins20/20 atL0/L1 and19/20 atL7, but0/20 atL6/L8/L9/L10 and both
serve-enabled variants. Greedy evaluation and stochastic training also differ.

The260-match suite includes all26 selection episodes (same profile, side, initial
serve and seed);234additional episodes are added. It is an expanded evaluation,
not an entirely held-out evaluation seed set. This overlap was checked from the
stored episode keys. No extra held-out audit or multi-seed training was run here.

## Reproducible artifacts

`measurements/pikachu_court_penalty_diagnostics_20261022/`:

- `collect.py`: full event extraction, checkpoint checks, windowed statistics.
- `metrics.json`: both runs, metric summaries, checkpoint integrity and stored audits.
- `series.json`: all non-episode-return scalar series.
- `derived.json`: outcome/reward density and paired-audit calculations.
- `plot.py`, `training_diagnostics.png`:12-panel comparison; blue current, gray baseline.

The figure uses25-rollout moving means and5-diagnostic moving means. Faint lines are
raw recorded values. Square/X markers show the260-game best/final expanded evaluations.
Only static analysis artifacts were written; completed training runs remain frozen.
