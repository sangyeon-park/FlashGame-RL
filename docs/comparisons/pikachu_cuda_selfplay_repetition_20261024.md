# Self-play evaluation repetition timeout (2026-10-24)

User requested timeout classification when an observable stalling pattern repeats. This changes evaluation only; PPO settings and current-policy versus current-policy training remain fixed.

The CUDA evaluator samples its 35 physical observation features plus the greedy policy action every four frames. An identical periodic sequence must repeat at least four times over at least 256 rally frames without a point; supported sampled periods are 4 through 4096 frames. Matching is exact. This is an observable recurrence heuristic, not a proof of an infinite cycle: hidden opponent memory and RNG are not included. Long non-repeating play remains uncapped.

Detected games preserve their scores and record `termination_reason=repetition_timeout`, `timeout=true`, `completed=false`, period and repetition count. They cannot satisfy the 26/26 screening or 260/260 final gate. Training retains the existing 1800-frame timeout and -1 reward to both learners.

The old frozen run was blocked in iteration180 evaluation and could not hot-reload this check. Its latest saved paired state was iteration170. Both models, AdamW states, physical worlds, environment generator and policy RNG were restored from those checkpoints into a new frozen snapshot. Iterations171-180 are replayed. The original models were fresh left seed11 and right seed10; no DuckLL-trained weights are transferred. Prior files remain preserved.

Authoritative pointer: `measurements/pikachu_cuda_selfplay_run.json`.
Continuation group: `measurements/pikachu_cuda_selfplay_repetition_20261024_094636`.
Restoration details, checkpoint file hashes and source hashes are pinned in that group's manifest and restoration_plan.json. Runtime restoration is recorded in output/resume_audit.json. Historical evaluation results used no repetition timeout and are separate from new results.

Validation: seven CUDA/unit tests passed, including periodic versus nonperiodic signatures, score preservation, timeout rejection by both gates, exact continuation model/physics equivalence against uninterrupted toy training, single-serve screening/balanced final coverage and fresh initialization/self-play-only updates.
