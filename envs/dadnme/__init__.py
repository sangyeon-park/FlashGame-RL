"""Lazy Dad 'n Me registration for the common Gymnasium/PQN/PPO interfaces."""
from dataclasses import replace
import json
from pathlib import Path

from envs.interfaces import GameDefinition, GameSpec
from .config import DadConfig


class DadGame(GameDefinition):
    spec = GameSpec('dadnme', 'FlashGameRL/DadNMe-v0', 256, 36, 'swf', render_fps=45)
    on_policy_algorithms = ('ppo', 'pqn')

    def resolve_config(self, config=None, *, task=None, **overrides):
        if task not in (None, 'clear'):
            raise ValueError('Dad n Me supports task=clear')
        if isinstance(config, (str, Path)):
            config = json.loads(Path(config).read_text(encoding='utf-8'))
        if isinstance(config, dict):
            config = DadConfig.from_dict(config)
        if config is not None and not isinstance(config, DadConfig):
            raise TypeError('Expected DadConfig, dict or JSON path')
        result = replace(config or DadConfig(), **overrides)
        result.validate()
        return result

    def dimensions(self, config):
        return config.observation_dim, self.spec.action_dim

    def create_batch(self, config, num_envs, device, *, seed=None, autoreset=True):
        from .env import DadBatch
        return DadBatch(config, num_envs, device, seed=seed, autoreset=autoreset)

    def evaluate(self, model, config, *, random_policy=False, seed=10001):
        from .evaluate import evaluate
        return evaluate(model, config, random_policy=random_policy, seed=seed)
