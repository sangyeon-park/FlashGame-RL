"""Frozen CPU policies: refresh between rollouts, choose only at rally reset."""
import copy
import numpy as np
import torch


class OpponentPool:
    def __init__(self, config):
        self.config = config
        self.latest = None
        self.history = []
        self.generation = -1

    def update(self, model, iteration):
        if self.config.opponent != 'league':
            return
        if self.latest is not None and iteration % self.config.snapshot_interval:
            return
        frozen = copy.deepcopy(model).cpu().eval().requires_grad_(False)
        self.latest = frozen
        self.history.append(frozen)
        self.history = self.history[-self.config.pool_size:]
        self.generation = iteration

    def choose(self, rng):
        if self.config.opponent != 'league':
            return self.config.opponent
        if self.latest is None:
            # Scalar/Gym users have no learner to attach. Training always attaches
            # iteration zero before reset; report readiness in metadata as well.
            return 'builtin'
        sample = rng.random()
        if sample < self.config.builtin_probability:
            return 'builtin'
        if sample < self.config.builtin_probability+self.config.latest_probability:
            return self.latest
        historical = self.history[:-1] or self.history
        return historical[int(rng.integers(len(historical)))]

    @torch.no_grad()
    def actions(self, opponents, observations, rng):
        result = np.full(len(opponents), -1, dtype=np.int64)
        groups = {}
        for i, policy in enumerate(opponents):
            if isinstance(policy, str):
                if policy == 'random': result[i] = rng.integers(18)
            else:
                groups.setdefault(id(policy), (policy, []))[1].append(i)
        for policy, rows in groups.values():
            logits = policy(torch.from_numpy(observations[rows])).double().numpy()
            probabilities = np.exp(logits-logits.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            # Local RNG: opponent sampling must not consume the learner's Torch RNG.
            samples = rng.random(len(rows))
            result[rows] = (probabilities.cumsum(axis=1) < samples[:,None]).sum(axis=1).clip(0,17)
        return result

    def metadata(self):
        return dict(mode=self.config.opponent, generation=self.generation,
                    policy_attached=self.latest is not None,
                    pool_size=len(self.history),
                    builtin_probability=self.config.builtin_probability,
                    latest_probability=self.config.latest_probability)
