"""Small, runnable extensions; no benchmark fidelity/performance claim.

Import this module or pass --plugin examples.extending. Registration is the
only connection to core code: no central switch statement needs editing.
"""
import argparse
from dataclasses import dataclass, asdict, replace
import json
from pathlib import Path
import torch
from torch import nn
import flashgame_rl
from envs.interfaces import StepBatch
from envs.interfaces import GameSpec, GameDefinition, BatchEnvironment
from models.interfaces import QNetwork, ModelDefinition
from algorithms.interfaces import ReplayAlgorithm, AlgorithmDefinition


@dataclass(frozen=True)
class CounterConfig:
    game: str = 'extension-counter'
    horizon: int = 8
    eval_episodes: int = 2
    eval_max_steps: int = 12

    def validate(self):
        if self.game != 'extension-counter' or min(self.horizon, self.eval_episodes, self.eval_max_steps) < 1:
            raise ValueError('Invalid counter task configuration')

    def to_dict(self): return asdict(self)


class CounterBatch(BatchEnvironment):
    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        self.config, self.num_envs, self.device = config, num_envs, torch.device(device)
        self.autoreset, self.closed = autoreset, False
        self.position = torch.zeros(num_envs, device=self.device)
        self.frames = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.returns = torch.zeros(num_envs, device=self.device)

    def observations(self):
        return torch.stack((self.position/3, self.frames.float()/self.config.horizon), dim=-1).clone()

    def reset(self, *, seed=None, options=None):
        if options: raise ValueError('Only full reset is supported')
        if self.closed: raise RuntimeError('Environment is closed')
        # This tutorial is deterministic; seed does not randomize the start.
        self.position.zero_(); self.frames.zero_(); self.returns.zero_()
        return self.observations()

    def step(self, actions, *, active_mask=None):
        if self.closed: raise RuntimeError('Environment is closed')
        if active_mask is not None: raise ValueError('Counter does not support active_mask')
        if not torch.all((actions >= 0) & (actions < 3)): raise ValueError('Counter actions are 0,1,2')
        self.position += actions-1
        self.frames += 1
        success = self.position >= 3
        terminated = success | (self.position <= -3) | (self.frames >= self.config.horizon)
        reward = (actions-1).float()*.1 + success.float() - (self.position <= -3).float()
        self.returns += reward
        final = self.observations()
        result = StepBatch.from_transition(obs=final, rewards=reward.clone(), terminated=terminated.clone(),
            truncated=torch.zeros_like(terminated), final_obs=final.clone(), episode_frames=self.frames.clone(),
            episode_returns=self.returns.clone(), episode_success=success.clone(), transition_frames=torch.ones_like(self.frames))
        if self.autoreset:
            self.position[terminated] = 0; self.frames[terminated] = 0; self.returns[terminated] = 0
            result.obs = self.observations()
        return result

    def close(self): self.closed = True


class CounterGame(GameDefinition):
    spec = GameSpec('extension-counter', 'FlashGameRL/ExtensionCounter-v0', 2, 3, 'tutorial')
    on_policy_algorithms = ('pqn', 'ppo')

    def resolve_config(self, config=None, *, task=None, **overrides):
        if task is not None: raise ValueError('No named task in this tutorial')
        if isinstance(config, (str, Path)): config = json.loads(Path(config).read_text(encoding='utf-8'))
        if isinstance(config, dict): config = CounterConfig(**config)
        return replace(config or CounterConfig(), **overrides)

    def create_batch(self, config, num_envs, device, *, seed=None, autoreset=True):
        return CounterBatch(config, num_envs, device, seed=seed, autoreset=autoreset)


class ResidualQ(QNetwork):
    def __init__(self, observation_dim, action_dim, hidden_size, layer_norm=False):
        super().__init__()
        self.input = nn.Linear(observation_dim, hidden_size)
        self.hidden = nn.Linear(hidden_size, hidden_size)
        self.norm1 = nn.LayerNorm(hidden_size) if layer_norm else nn.Identity()
        self.norm2 = nn.LayerNorm(hidden_size) if layer_norm else nn.Identity()
        self.activation1, self.activation2 = nn.ReLU(), nn.ReLU()
        self.output = nn.Linear(hidden_size, action_dim)

    def representation(self, x):
        hidden = self.activation1(self.norm1(self.input(x.float())))
        return self.norm2(hidden+self.hidden(hidden))

    def forward_features(self, x): return self.activation2(self.representation(x))
    def forward(self, x): return self.output(self.forward_features(x))
    def forward_with_representation(self, x):
        signed = self.representation(x)
        return self.output(self.activation2(signed)), signed


class ResidualDefinition(ModelDefinition):
    name = 'residual_q'
    supported_algorithms = ('pqn', 'example_q')
    def build(self, config):
        return ResidualQ(config['observation_dim'], config['action_dim'], config['hidden_size'], config.get('layer_norm',False))


@dataclass(frozen=True)
class ExampleConfig:
    algorithm: str = 'example_q'
    model: str = 'residual_q'
    hidden_size: int = 16
    observation_dim: int = 2
    action_dim: int = 3
    learning_rate: float = .001
    gamma: float = .99
    def validate(self):
        if self.algorithm != 'example_q' or self.learning_rate <= 0 or not 0 <= self.gamma <= 1:
            raise ValueError('Invalid tutorial learner config')
    def to_dict(self): return asdict(self)


class ExampleLearner(ReplayAlgorithm):
    def __init__(self, config, networks):
        self.config, self.model = config, networks['model']
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
    def update(self, batch):
        prediction = self.model(batch['obs']).gather(1, batch['actions'][:, None]).squeeze(1)
        with torch.no_grad():
            target = batch['rewards']+self.config.gamma*~batch['terminated']*self.model(batch['next_obs']).max(-1).values
        loss = (prediction-target).square().mean()
        self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
        return float(loss.detach())


class ExampleAlgorithm(AlgorithmDefinition):
    name, default_model = 'example_q', 'residual_q'
    supported_games = ('extension-counter',)
    def create(self, config, device, networks): return ExampleLearner(config, networks)
    def evaluate_main(self):
        from training.evaluate import builtin_main
        return builtin_main()
    def train_main(self):
        # Deliberately small one-step Q learning tutorial; not a benchmark algorithm.
        from algorithms.registry import make_algorithm
        from envs.registry import game_definition
        from training.checkpoints import write_json
        parser = argparse.ArgumentParser(description='Tutorial algorithm extension')
        parser.add_argument('--algorithm', choices=(self.name,), default=self.name)
        parser.add_argument('--game', choices=self.supported_games, default=self.supported_games[0])
        parser.add_argument('--model', choices=(self.default_model,), default=self.default_model)
        parser.add_argument('--total-timesteps', type=int, required=True)
        parser.add_argument('--output', type=Path, required=True)
        parser.add_argument('--seed', type=int, default=1)
        args = parser.parse_args()
        if args.total_timesteps < 1: parser.error('total-timesteps must be positive')
        torch.manual_seed(args.seed)
        config = ExampleConfig()
        agent = make_algorithm(config, game=args.game)
        args.output.mkdir(parents=True, exist_ok=False)
        env_config = CounterConfig()
        env = flashgame_rl.make_tensor_env(args.game, config=env_config)
        try:
            obs = env.reset(seed=args.seed)
            print(agent.model, config.to_dict(), flush=True)
            for step in range(1, args.total_timesteps+1):
                actions = torch.randint(0, 3, (1,))
                result = env.step(actions)
                done = result.terminated | result.truncated
                next_obs = torch.where(done[:, None], result.final_obs, result.obs)
                agent.update(dict(obs=obs, actions=actions, rewards=result.rewards,
                                  terminated=result.terminated, next_obs=next_obs))
                obs = result.obs
            metrics = game_definition(args.game).evaluate(agent.model, env_config)
            torch.save(dict(config=config.to_dict(), env_config=env_config.to_dict(), model_state_dict=agent.model.state_dict(),
                            global_step=step, eval=metrics), args.output/'final.pt')
            write_json(args.output/'status.json', dict(state='completed', global_step=step))
        finally: env.close()


flashgame_rl.register_game(CounterGame())
flashgame_rl.register_model(ResidualDefinition())
flashgame_rl.register_algorithm(ExampleAlgorithm())
