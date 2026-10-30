# CLOP rollout optimization — 2026-10-30

## Result and protocol

Original Nape CPU physics remains enabled. Main PPO/PQN training is stopped; the following are disposable benchmarks only. Original training checkpoints are unchanged.

Environment-only throughput: 128 environments, identical random action tape (seed 971), 8 warm-up batches followed by 128 timed batches (16,384 transitions), three repetitions, median. Policy inference, PPO updates, evaluation and startup are excluded. QWOP uses the HTML5 backend used by the record configuration, with six browser processes. CLOP uses Node direct physics.

| Configuration | Transitions/second |
|---|---:|
| CLOP original, 6 workers | 1,032.0 |
| CLOP static/static skip, 6 workers | 1,369.4 |
| CLOP static/static skip + conservative terrain culling, 6 workers | 1,417.7 |
| CLOP optimized, 8 workers | 1,351.0 |
| CLOP optimized, 12 workers | 1,330.8 |
| QWOP, 6 workers | 9,337.0 |

The adopted optimization improves throughput by approximately 37% (environment time down 27%). QWOP remains approximately 6.6 times faster. Original-versus-skip and optimized-versus-QWOP were separate benchmark blocks on the same machine; these are short-run measurements, not a full-training ETA.

## Implementation

`sweep_fast.cjs` patches only the direct runtime's broadphase collision-candidate search. Static terrain shapes cannot collide with each other, so those comparisons are skipped. Static shapes whose AABB is outside the union AABB of all non-static bodies are also excluded conservatively. The original full sweep sorting and relative narrow-phase candidate order are retained. Non-finite bounds disable terrain culling. Per-space scratch references are released on clear.

Default `CLOP_SWEEP_OPT=2`; `0` selects the original implementation and `1` selects static/static skipping only. GPU export remains unmodified. `CLOP_SWEEP_AUDIT=1` compares the exact ordered narrow-phase candidate identities against the original implementation before executing physics.

No change to substeps, solver iterations, observation/reward/action semantics or numeric precision. CLOP executes eight Nape substeps per game frame, with velocity/position iteration settings 17/7. The compared QWOP backend executes one physics step with settings 5/5. These are different engines and workloads, so the counts are explanatory rather than a predicted speed ratio.

A further experimental static-region cache was tried in three alternating repetitions: mode 2 median 1,373.1 versus cached median 1,382.0 transitions/s, with one cached result falling to 1,077.6. It was removed because the gain did not justify added invalidation complexity. Increasing workers beyond six also did not help.

## Fidelity checks

- Original SWF/Ruffle golden data: exact equality for 1,920 observations, plus 2,048 observations and statistics from longer trajectories.
- Independently saved learned policies: 3,087 and 3,713 action frames reproduce exact saved cumulative reward, position samples, terminal score and outcome.
- Ordered collision-candidate audit at four terrain positions.
- CLOP tests include heap lifetime/reset regression. Nine tests passed, one slow full-CUDA test skipped (the full-CUDA backend is unchanged).

These checks establish parity for the tested trajectories; they are not an exhaustive proof over all reachable states.

## Evidence and reproduction

Artifacts: `measurements/clop_rollout_opt_20261030/` contains `baseline.cpuprofile`, `optimized.cpuprofile`, `sweep_speed/report.json`, `workers/report.json`, `cache_speed/report.json`, `validation/parity.json`, `final_tests.log` and `source_hashes.json`.

Run with repository Python environment:

```powershell
python -m tools.benchmark.clop_sweep --help
python -m tools.benchmark.clop_workers --help
python -m games.clop.validate_sweep --output measurements/clop_sweep_recheck
$env:CLOP_TEST_CUDA='1'
python -m unittest tests.test_clop -v
```

The largest remaining measured costs are collision search and Nape collision/constraint solving. Getting close to QWOP likely requires a substantially different execution implementation (for example native compiled Nape with validated arithmetic/order), beyond this measured JavaScript optimization. Reducing solver work would change the requested original physics and was not used.

## Matched PPO rollout plus update timing

Same stopped checkpoint and copied optimizer state, 128 environments x 32 steps, hidden size 512, 2 warm-up plus 4 timed rollouts, 3 repetitions per device. Benchmarks use disposable models; the checkpoint SHA256 was verified unchanged.

| Device | Before (seconds/4096 transitions) | After | Speedup |
|---|---:|---:|---:|
| cpu | 4.448 | 3.389 | 1.31x |
| cuda | 4.466 | 3.580 | 1.25x |

Source: `ppo_timing/report.json`, compared with `measurements/clop_device_timing_20261030_final/report.json`. Includes policy, environment and PPO update, excludes startup, greedy evaluation, TensorBoard and plasticity diagnostics. Device RNGs can differ, so this is matched configuration rather than identical trajectories. Short benchmark projections are not full-training ETA.
