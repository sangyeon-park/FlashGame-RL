"""Fancy Pants task settings, independent of learner hyperparameters."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class FancyConfig:
    game: str = 'fancypants'
    workers: int = 6
    # Decisions per episode; each decision holds its key combination for `action_repeat` game
    # frames (the game's own frame limiter runs it at 30 fps).
    max_episode_steps: int = 9000
    # Truncate after this many decisions without a new best route distance (env_core.cjs); 0 = never.
    stall_steps: int = 450
    # 'route': approach reward from the route distance field (nav.cjs), shown in the observation;
    # 'explore': per-episode novelty reward for new 64 px cells, no route distance (env_core.cjs);
    # 'route_explore': both rewards, route observation; 'route_count': as route_explore with a
    # count-based cell bonus 0.05/sqrt(episodes that entered the cell, per worker process).
    reward_mode: str = 'route'
    eval_max_steps: int = 9000
    eval_episodes: int = 8
    # Level 1 ignores the clock seed, so greedy episodes repeat exactly and a greedy policy can lock
    # into one action where nothing changes; 'sampled' draws actions from the policy (fixed torch seed).
    eval_policy: str = 'sampled'
    action_repeat: int = 2
    seed: int = 1

    @property
    def observation_dim(self):
        from games.fancypants.runtime import OBSERVATION_DIM
        return OBSERVATION_DIM

    @classmethod
    def from_dict(cls, values):
        return cls(**dict(values))

    def validate(self):
        if self.game != 'fancypants':
            raise ValueError('FancyConfig requires game=fancypants')
        for name in ('workers', 'max_episode_steps', 'eval_max_steps', 'eval_episodes', 'action_repeat'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.stall_steps) is not int or self.stall_steps < 0:
            raise ValueError('stall_steps must be a nonnegative integer')
        if self.reward_mode not in ('route', 'explore', 'route_explore', 'route_count'):
            raise ValueError("reward_mode must be 'route', 'explore', 'route_explore' or 'route_count'")
        if self.eval_policy not in ('sampled', 'greedy'):
            raise ValueError("eval_policy must be 'sampled' or 'greedy'")
        if type(self.seed) is not int:
            raise ValueError('seed must be an integer')

    def to_dict(self):
        return asdict(self)
