"""Task settings for the Korean flash games (games/kflash), independent of learner hyperparameters."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class KFlashConfig:
    game: str = 'ramen'
    workers: int = 6
    # Decisions per episode before truncation; one decision is a macro of mouse events lasting a few
    # game frames (games/<id>/game.cjs). A whole round normally ends on the game's own timer first.
    max_episode_steps: int = 2000
    eval_max_steps: int = 2000
    eval_episodes: int = 8
    # These games are deterministic given the mouse input, so greedy episodes repeat exactly;
    # 'sampled' draws actions from the policy (fixed torch seed) to see the policy's spread.
    eval_policy: str = 'sampled'
    seed: int = 1

    @property
    def info(self):
        from games.kflash.runtime import game_info
        return game_info(self.game)

    @property
    def observation_dim(self):
        return self.info['observation_dim']

    @classmethod
    def from_dict(cls, values):
        return cls(**dict(values))

    def validate(self):
        from games.kflash.runtime import GAMES
        if self.game not in GAMES:
            raise ValueError(f'KFlashConfig.game must be one of {tuple(GAMES)}')
        for name in ('workers', 'max_episode_steps', 'eval_max_steps', 'eval_episodes'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.eval_policy not in ('sampled', 'greedy'):
            raise ValueError("eval_policy must be 'sampled' or 'greedy'")
        if type(self.seed) is not int:
            raise ValueError('seed must be an integer')

    def to_dict(self):
        return asdict(self)
