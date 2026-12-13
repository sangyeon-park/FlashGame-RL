"""Original Flash QWOP registration, with lazy process startup."""
import json
from dataclasses import replace
from pathlib import Path
from envs.interfaces import GameDefinition, GameSpec
from envs.qwop.flash.config import FlashConfig


class QWOPFlashGame(GameDefinition):
    spec = GameSpec('qwop/flash','FlashGameRL/QWOP-v0',253,16,'swf',version='flash')
    on_policy_algorithms = ('ppo','pqn')
    track_finish_time = True

    def resolve_config(self, config=None, *, task=None, **overrides):
        if task not in (None,'humanoid+speed'):
            raise ValueError('Flash currently implements the record humanoid+speed task')
        if isinstance(config,(str,Path)):
            config = json.loads(Path(config).read_text(encoding='utf-8'))
        if isinstance(config,dict):
            config = FlashConfig.from_dict(config)
        if config is not None and not isinstance(config,FlashConfig):
            raise TypeError('Expected FlashConfig, dict or JSON path')
        result = replace(config or FlashConfig(),**overrides)
        result.validate()
        return result

    def dimensions(self, config):
        return len(config.qwop_observation_features),16

    def create_batch(self, config, num_envs, device, *, seed=None, autoreset=True):
        from envs.qwop.flash.env import FlashBatch
        return FlashBatch(config,num_envs,device,seed=seed,autoreset=autoreset)

    def evaluate(self, model, config, *, random_policy=False, seed=10001):
        from envs.qwop.flash.evaluate import evaluate
        return evaluate(model,config,random_policy=random_policy,seed=seed)
