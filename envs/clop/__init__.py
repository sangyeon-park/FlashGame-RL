"""Lazy CLOP registration for the common Gymnasium/PQN/PPO interfaces."""
from dataclasses import replace
import json
from pathlib import Path

from envs.interfaces import GameDefinition, GameSpec
from .config import ClopConfig


class ClopGame(GameDefinition):
    spec = GameSpec('clop', 'FlashGameRL/CLOP-v0', 358, 16, 'swf', render_fps=60)
    on_policy_algorithms = ('ppo', 'pqn')

    def resolve_config(self, config=None, *, task=None, **overrides):
        if task not in (None, 'progress'):
            raise ValueError('CLOP supports task=progress')
        if isinstance(config, (str, Path)):
            config = json.loads(Path(config).read_text(encoding='utf-8'))
        if isinstance(config, dict):
            config = ClopConfig.from_dict(config)
        if config is not None and not isinstance(config, ClopConfig):
            raise TypeError('Expected ClopConfig, dict or JSON path')
        result = replace(config or ClopConfig(), **overrides)
        result.validate()
        return result

    def create_batch(self, config, num_envs, device, *, seed=None, autoreset=True):
        if config.backend=='cuda-nape':
            from .gpu_env import CudaClopBatch
            return CudaClopBatch(config,num_envs,device,seed=seed,autoreset=autoreset)
        from .env import ClopBatch
        return ClopBatch(config, num_envs, device, seed=seed, autoreset=autoreset)

    def evaluate(self, model, config, *, random_policy=False, seed=10001):
        from .evaluate import evaluate
        return evaluate(model, config, random_policy=random_policy, seed=seed)
