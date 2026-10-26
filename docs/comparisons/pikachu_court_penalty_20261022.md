# Right-court DuckLL PPO: nonterminal own-court penalty .01

User-authorized single fresh experiment, 2026-10-22 (Asia/Seoul).

Baseline: `runs/pikachu-volleyball/ppo_right_duckll30m_fixedenv_randomx_seed3_20261022_010514`.
Baseline artifacts and frozen sources remain unchanged. No checkpoint transfer.

## Reward

One action advances one physical frame. Before any autoreset, inspect the resulting
physical ball-center x coordinate (raw feature 26, without canonical mirroring).
On nonterminal frames give -0.01 when x>216 for the right learner; the implementation
also handles a left learner using x<216. At exactly x=216 there is no court cost.
On terminal frames use only +1 for a won rally, -1 for a lost/timed-out rally.
No extra court cost on terminals. Rally time limit remains 1,800 physical frames.

`episode_returns` records the entire undiscounted shaped rally return. Metadata
separately records terminal reward sum, own-court cost sum, all/nonterminal frame
counts and nonterminal own-court occupancy fraction, measured before autoresets.
The occupancy statistic includes the whole training history of the environment,
not a sliding window. The raw win/loss/timeout counters remain separate.

## Instantiated model and resolved training setup

```text
36 transport columns (35 observations plus right-side routing tag)
    -> discard tag; assert right side
35 -> Linear512 -> ReLU -> Linear512 -> ReLU
                                      +-> Linear18 (categorical policy)
                                      +-> Linear1  (value)
```

Single right-court actor-critic, 290,835 parameters, no left neural model.
Fresh seed4 (baseline seed3). AdamW lr0.0001 fixed, eps1e-8, weight_decay0.
Gamma0.99, GAE lambda0.95, clip0.2, value clipping on, normalized advantages,
entropy coefficient0.01, value coefficient0.5, gradient clipping10.
No LayerNorm, no SIGReg, CPU, one Torch thread.

250 physical worlds, 125 frames per rollout: batch31,250, minibatch125,
250 minibatches, two epochs, 500 optimizer updates per rollout. 960 rollouts:
exactly30,000,000 right-learner transitions and physical world frames.
No curriculum. Each world's left DuckLL profile is drawn uniformly from13 profiles
once at construction and remains fixed across resets. Every training rally starts
with uniformly sampled integer ball x in[20,432], y0, vx0, vy1; original player
positions. Remaining start, serve and sampling rules are unchanged.

The changed seed affects initial weights, random starts and fixed-world profile
assignments. This single run is exploratory, not a controlled multi-seed causal
estimate of the shaping effect.

## Evaluation and execution

Selection every100 rollouts uses the same26 original-start, right-only, greedy
15-point DuckLL matches (13 profiles x2 initial serves), without shaping.
Best/final each receive a separate260-match audit (13x20, ten per serve).
Selection remains macro match win rate. No shaped-return checkpoint selection.
Evaluate actual wins, losses and unresolved timeouts alongside training occupancy;
a fall in timeouts that merely increases losses is not success.

Launch entry points: `python -m experiments.pikachu.court_penalty`, then
`python -m experiments.pikachu.launch --pointer measurements/pikachu_prepared_right_duckll_courtpenalty01.json`.
Preparation instantiates the exact model, freezes sources/assets and pins Node.
The hidden detached supervisor uses the existing bounded12GiB process job.
A discarded full-rollout PPO update validates execution before fresh reinitialization.
Initial model hashes must match preparation and the actual training run.
Stop after30m plus audits; no automatic resume, extension or extra seed.

Regression evidence is stored under the experiment group's `validation/`.
The active group/output are recorded in `measurements/pikachu_active_run.json`.

## Verified launch

Started2026-10-22 10:55:13+09:00. Group:
`measurements/pikachu_ppo_right_duckll_courtpenalty01_20261022_105443`.
Output: `runs/pikachu-volleyball/ppo_right_duckll_courtpenalty0130m_fixedenv_randomx_seed4_20261022_105443`.
All42 Pikachu tests passed (20.805s); the four new reward tests also passed separately.
The exact512-wide model's discarded preflight update passed. At10:56:03, actual
fresh training had62,500 transitions; all754 frozen source hashes matched.
Preparation, preflight and actual training initial hashes all matched
`7be308803623511fa4b554900d51621e2ebeac2afdc135a8dced725a52537ca5`.
Baseline configuration comparison confirmed only seed3->4 and reward cost0->.01.
The completed transition count matched reward-statistics frame count;34,712
nonterminal own-court frames incurred total cost-347.12. This is a startup
verification, not a performance result. See group `startup_check.json`.
