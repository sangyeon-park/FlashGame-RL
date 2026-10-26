"""Registered without starting Node or downloading assets at import time."""
import json
from dataclasses import replace
from pathlib import Path

from envs.interfaces import GameDefinition, GameSpec
from envs.pikachu_volleyball.config import PikachuConfig


class PikachuGame(GameDefinition):
    spec = GameSpec('pikachu-volleyball','FlashGameRL/PikachuVolleyball-v0',36,18,'javascript',render_fps=25)
    on_policy_algorithms = ('ppo',)

    def resolve_config(self, config=None, *, task=None, **overrides):
        if task is not None: raise ValueError('Pikachu has no named task presets')
        if isinstance(config,(str,Path)):
            config = json.loads(Path(config).read_text(encoding='utf-8'))
        if isinstance(config,dict): config = PikachuConfig(**config)
        if config is not None and not isinstance(config,PikachuConfig):
            raise TypeError('Expected PikachuConfig, dict or JSON path')
        result = replace(config or PikachuConfig(),**overrides)
        result.validate()
        return result

    def create_batch(self, config, num_envs, device, *, seed=None, autoreset=True):
        if config.backend == 'cuda':
            if config.opponent=='duckll13':
                from envs.pikachu_volleyball.duckll_cuda import CudaMasteryDuckLLBatch
                from envs.pikachu_volleyball.mastery import VIDEO_ORDER
                settings=dict(order=list(VIDEO_ORDER),pass_wins=13,pass_streak=2,
                    current_probability=.75,ball_jitter=12,player_jitter=4)
                return CudaMasteryDuckLLBatch(config,num_envs,device,seed=seed,settings=settings,autoreset=autoreset)
            from envs.pikachu_volleyball.cuda import PikachuCudaBatch
            return PikachuCudaBatch(config,num_envs,device,seed=seed,autoreset=autoreset)
        if config.opponent == 'duckll13':
            from envs.pikachu_volleyball.duckll import DuckLLBatch
            return DuckLLBatch(config,num_envs,device,seed=seed,autoreset=autoreset)
        if config.opponent == 'current_selfplay':
            from envs.pikachu_volleyball.selfplay import PikachuSelfPlayBatch
            return PikachuSelfPlayBatch(config,num_envs,device,seed=seed,autoreset=autoreset)
        from envs.pikachu_volleyball.env import PikachuBatch
        return PikachuBatch(config,num_envs,device,seed=seed,autoreset=autoreset)

    def evaluate(self, model, config, *, random_policy=False, seed=10001):
        from envs.pikachu_volleyball.evaluate import evaluate
        return evaluate(model,config,random_policy=random_policy,seed=seed)
