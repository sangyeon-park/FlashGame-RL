"""Lazy registration of the Korean flash games (games/kflash) for the common Gymnasium/PQN/PPO interfaces."""
from dataclasses import replace
import json
from pathlib import Path

from envs.interfaces import GameDefinition, GameSpec
from .config import KFlashConfig

GYM_NAMES = {'ramen': 'RamenShop', 'mandu': 'GohyangMandu', 'nunbit': 'Nunbit', 'jukrim': 'Jukrim', 'gogi': 'Gogi', 'lemonade': 'Lemonade'}


class KFlashGame(GameDefinition):
    on_policy_algorithms = ('ppo', 'pqn')

    def __init__(self, game):
        from games.kflash.runtime import game_info
        info = game_info(game)
        self.game = game
        self.spec = GameSpec(game, f'FlashGameRL/{GYM_NAMES.get(game, game)}-v0', info['observation_dim'], info['actions'],
                             'swf', render_fps=info['fps'])

    def resolve_config(self, config=None, *, task=None, **overrides):
        if task not in (None, 'round'):
            raise ValueError(f'{self.game} supports task=round')
        if isinstance(config, (str, Path)):
            config = json.loads(Path(config).read_text(encoding='utf-8'))
        if isinstance(config, dict):
            config = KFlashConfig.from_dict(config)
        if config is not None and not isinstance(config, KFlashConfig):
            raise TypeError('Expected KFlashConfig, dict or JSON path')
        if config is None:
            from games.kflash.runtime import game_info
            steps = game_info(self.game)['max_steps']
            config = KFlashConfig(game=self.game, max_episode_steps=steps, eval_max_steps=steps)
        result = replace(config, **overrides)
        result.validate()
        return result

    def dimensions(self, config):
        return config.observation_dim, self.spec.action_dim

    def create_batch(self, config, num_envs, device, *, seed=None, autoreset=True):
        from .env import KFlashBatch
        return KFlashBatch(config, num_envs, device, seed=seed, autoreset=autoreset)

    def evaluate(self, model, config, *, random_policy=False, seed=10001):
        from .evaluate import evaluate
        return evaluate(model, config, random_policy=random_policy, seed=seed)
