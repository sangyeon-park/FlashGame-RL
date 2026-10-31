"""CLOP task settings, independent of learner hyperparameters."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ClopConfig:
    game: str = 'clop'
    workers: int = 6
    max_episode_steps: int = 18000
    eval_max_steps: int = 18000
    eval_episodes: int = 1
    reward_mode: str = 'progress'
    action_repeat: int = 1
    # Native C++ Nape matches direct bit for bit (games.clop.validate_native) and is faster.
    backend: str = 'native'
    # Ruffle desktop (Windows UCRT) or Ruffle web (wasm Rust libm) transcendental math.
    math: str = 'desktop'

    @classmethod
    def from_dict(cls,values):
        values=dict(values)
        values.setdefault('backend','ruffle')  # Preserve old checkpoint provenance.
        return cls(**values)

    def validate(self):
        if self.game != 'clop':
            raise ValueError('ClopConfig requires game=clop')
        for name in ('workers', 'max_episode_steps', 'eval_max_steps', 'eval_episodes'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.reward_mode != 'progress' or self.action_repeat != 1:
            raise ValueError('CLOP supports progress reward and one update per action')
        if self.backend not in ('ruffle','direct','native','direct-cuda-controls','cuda-nape'):
            raise ValueError('CLOP backend must be ruffle, direct, native, direct-cuda-controls or cuda-nape')
        if self.math not in ('desktop', 'web'):
            raise ValueError('CLOP math must be desktop or web')
        if self.math == 'web' and self.backend not in ('direct', 'native'):
            raise ValueError('CLOP web math is available for the direct and native backends')

    def to_dict(self):
        return asdict(self)
