"""Lazy game registration, configuration and builtin factories."""
import json
from dataclasses import replace, is_dataclass
from copy import copy
from pathlib import Path
from configs.schema import EnvConfig
from runtime.paths import resource_path
from envs.interfaces import GameDefinition, GameSpec, BatchEnvironment
from envs.walk_the_stork.state import observation_dim as stork_dimension
from envs.struggling.state import observation_dim as struggling_dimension
from envs.qwop.state import observation_dim as qwop_dimension

# === Builtin factory and batch bridge ===
class BuiltinGame(GameDefinition):
    on_policy_algorithms = ('pqn', 'ppo')

    def __init__(self, spec):
        self.spec = spec

    def resolve_config(self, config=None, *, task=None, **overrides):
        game = self.spec.id
        if config is None:
            path = 'RL/qwop_env.json' if game == 'qwop' else 'RL/approved_env.json'
            config = EnvConfig(**json.loads(resource_path(path).read_text(encoding='utf-8')))
            if game == 'struggling': config = replace(config, eval_episodes=16)
        elif isinstance(config, (str, Path)):
            config = EnvConfig(**json.loads(Path(config).read_text(encoding='utf-8')))
        elif isinstance(config, dict): config = EnvConfig(**config)
        if not isinstance(config, EnvConfig): raise TypeError('config must be EnvConfig, dict or a JSON path')
        if task is not None:
            if game != 'qwop': raise ValueError('Named reward tasks currently apply to QWOP only')
            overrides['qwop_reward_mode'] = 'run' if task == 'humanoid' else task
            presets = {
                'landing_dense': dict(qwop_time_penalty=.01, qwop_success_reward=20., death_reward=-5., qwop_progress_cap=150.),
                'completion_priority': dict(qwop_time_penalty=.02, qwop_success_reward=100., death_reward=-50., qwop_progress_cap=100.),
            }
            overrides = {**presets.get(task, {}), **overrides}
        config = replace(config, game=game, **overrides)
        config.validate()
        return config

    def dimensions(self, config):
        from importlib import import_module
        state = import_module('envs.'+self.spec.id.replace('-', '_')+'.state')
        dim = state.observation_dim(config.qwop_observation_features) if self.spec.id=='qwop' else state.observation_dim()
        return dim, self.spec.action_dim

    def create_batch(self, config, num_envs, device, *, seed=None, autoreset=True):
        return BuiltinBatch(config, num_envs, device, seed=seed, autoreset=autoreset)

    def evaluate(self, model, config, *, random_policy=False, seed=10001):
        if self.spec.id == 'qwop':
            from training.evaluators.qwop import evaluate_qwop
            return evaluate_qwop(model, config, random_policy, seed)
        if self.spec.id == 'struggling':
            from training.evaluators.struggling import evaluate_struggling
            return evaluate_struggling(model, config, random_policy, seed)
        import torch
        from training.evaluation import evaluate
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return evaluate(model, config, random_policy)

class BuiltinBatch(BatchEnvironment):
    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        import torch
        self.config, self.num_envs, self.device = config, num_envs, torch.device(device)
        self.autoreset, self.closed = autoreset, False
        if config.game == 'walk-the-stork':
            from envs.walk_the_stork.env import VectorStorkEnv
            self.raw = VectorStorkEnv(num_envs, config, device)
        elif config.game == 'struggling':
            from envs.struggling.env import VectorStrugglingEnv
            self.raw = VectorStrugglingEnv(num_envs, config, device, seed=seed)
        else:
            from envs.qwop.env import VectorQWOPEnv
            self.raw = VectorQWOPEnv(num_envs, config, device)
            if hasattr(self.raw, 'set_autoreset'): self.raw.set_autoreset(autoreset)

    def reset(self, *, seed=None, options=None):
        if options: raise ValueError('Tensor reset currently supports a full reset only')
        if seed is not None and self.config.game == 'struggling':
            import numpy as np
            from games.struggling.simulator.score import CoinScore
            self.raw.rng = np.random.default_rng(seed)
            self.raw.coin_score = CoinScore(self.num_envs, seed)
        return self.raw.reset()

    def step(self, actions, *, active_mask=None):
        import torch
        if self.config.game != 'qwop':
            if active_mask is not None: raise ValueError('active_mask is supported by the QWOP batch backend only')
            return self.raw.step(actions, autoreset=self.autoreset)
        result = self.raw.step(actions) if active_mask is None else self.raw.step(actions, active_mask=active_mask)
        if active_mask is not None:
            active = torch.as_tensor(active_mask, dtype=torch.bool, device=self.device)
            duration = result.transition_frames if result.transition_frames is not None else torch.ones_like(active,dtype=torch.long)
            duration = torch.where(active,duration,0)
            if is_dataclass(result):
                result = replace(result, rewards=torch.where(active, result.rewards, 0.), terminated=result.terminated & active,
                                 truncated=result.truncated & active, transition_frames=duration)
            else:
                result = copy(result)
                result.rewards = torch.where(active, result.rewards, 0.)
                result.terminated = result.terminated & active
                result.truncated = result.truncated & active
                result.transition_frames = duration
        if self.config.finite_qwop_task:
            timeout = result.truncated
            if is_dataclass(result):
                result = replace(result, terminated=result.terminated | timeout, truncated=torch.zeros_like(timeout))
            else:
                result = copy(result)
                result.terminated = result.terminated | timeout
                result.truncated = torch.zeros_like(timeout)
            result.task_timeouts = timeout
        return result

    def final_observations(self, result):
        if result.final_obs is not None: return result.final_obs
        if self.config.game == 'walk-the-stork':
            from envs.walk_the_stork.env import observations
            return observations(self.raw._final_state, self.config.observation_divisor)
        return result.obs

    def close(self):
        if self.closed: return
        self.closed = True
        if hasattr(self.raw, 'close'): self.raw.close()


# === Public registration and creation ===
GAMES: dict[str, GameSpec] = {}

GAME_DEFINITIONS: dict[str, GameDefinition] = {}

def register_game(definition: GameDefinition):
    if not isinstance(definition, GameDefinition):
        raise TypeError('register_game expects a GameDefinition instance')
    spec = definition.spec
    if not isinstance(spec, GameSpec) or min(spec.observation_dim, spec.action_dim) < 1:
        raise ValueError('GameSpec must declare positive dimensions')
    if spec.id in GAMES or any(s.gym_id == spec.gym_id or s.id.replace('-', '_') == spec.id.replace('-', '_') for s in GAMES.values()):
        raise ValueError(f'Game already registered: {spec.id} / {spec.gym_id}')
    from gymnasium.envs.registration import register, registry
    if spec.gym_id in registry:
        raise ValueError(f'Gymnasium ID already registered: {spec.gym_id}')
    register(id=spec.gym_id, entry_point='envs.registry:make', vector_entry_point='envs.registry:make_vector', kwargs={'game': spec.id})
    GAMES[spec.id] = spec
    GAME_DEFINITIONS[spec.id] = definition

for _spec in (
    GameSpec('walk-the-stork', 'FlashGameRL/WalkTheStork-v0', stork_dimension(), 3, 'swf'),
    GameSpec('struggling', 'FlashGameRL/Struggling-v0', struggling_dimension(), 2, 'swf'),
    GameSpec('qwop', 'FlashGameRL/QWOP-v0', qwop_dimension(), 16, 'html5'),
):
    register_game(BuiltinGame(_spec))

from envs.pikachu_volleyball import PikachuGame
register_game(PikachuGame())

from envs.qwop_flash import QWOPFlashGame
register_game(QWOPFlashGame())

from envs.qwop_lyihub import QWOPLYiHubGame
register_game(QWOPLYiHubGame())

from envs.clop import ClopGame
register_game(ClopGame())

from envs.dadnme import DadGame
register_game(DadGame())

from envs.fancypants import FancyGame
register_game(FancyGame())

from envs.kflash import KFlashGame
from games.kflash.runtime import GAMES as _KFLASH_GAMES
for _game in _KFLASH_GAMES:
    register_game(KFlashGame(_game))

def game_spec(game):
    for spec in GAMES.values():
        if game in (spec.id, spec.gym_id, spec.id.replace('-', '_')):
            return spec
    raise ValueError(f'Unknown game {game!r}; choose from {tuple(GAMES)}')

def game_definition(game):
    return GAME_DEFINITIONS[game_spec(game).id]

def resolve_config(game, config=None, *, task=None, **overrides):
    definition = game_definition(game)
    resolved = definition.resolve_config(config, task=task, **overrides)
    if resolved.game != definition.spec.id:
        raise ValueError('Resolved config.game must match the registered game ID')
    resolved.validate()
    return resolved

def make_tensor_env(game, num_envs=1, device='cpu', *, config=None, seed=None, task=None, autoreset=True, **overrides):
    if type(num_envs) is not int or num_envs < 1: raise ValueError('num_envs must be a positive integer')
    from envs.adapters import TensorEnv
    return TensorEnv(resolve_config(game, config, task=task, **overrides), num_envs, device, seed=seed, autoreset=autoreset)

def make(game, *, config=None, task=None, render_mode=None, **overrides):
    from envs.adapters import GameEnv
    if render_mode is not None: raise ValueError('State-based environments support render_mode=None only')
    return GameEnv(resolve_config(game, config, task=task, **overrides))

def make_vector(game, num_envs=1, *, config=None, device='cpu', seed=None, task=None, **overrides):
    from envs.adapters import GameVectorEnv
    return GameVectorEnv(make_tensor_env(game, num_envs, device, config=config, seed=seed, task=task, **overrides))

