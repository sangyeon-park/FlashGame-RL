# CleanRL PPO reference

Repository: https://github.com/vwxyzjn/cleanrl

Pinned commit: `e421c2e50b81febf639fced51a69e2602593d50d`

Original file: `cleanrl/ppo.py`, saved unchanged as `cleanrl_ppo.py`.
Repository MIT license is saved unchanged as `CLEANRL_LICENSE`.

`RL/test_ppo.py` extracts the original Agent/Args/initialization and GAE/update
loops through Python AST to compare against the Stork adapter. This reference
file is not executed as a training entry point; Gymnasium and Tyro are not
required by the Stork implementation.

The PPO objectives, GAE and rollout/update parameters follow this reference.
At the user's request, new PPO runs instead use PQN's AdamW (eps 1e-8),
constant learning rate 2.5e-4, max gradient norm 10, and a shared 256x256
ReLU trunk with PyTorch default initialization. PPO LayerNorm is disabled by
default and only used when explicitly enabled; PQN keeps its enabled default.
Only the policy and
scalar value heads are separate. Plasticity and SIGReg use this shared trunk.
The original separate Tanh/orthogonal model is retained only for loading old
PPO checkpoints; the frozen reference above is unchanged.
