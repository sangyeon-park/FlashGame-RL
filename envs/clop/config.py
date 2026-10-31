"""CLOP task settings, independent of learner hyperparameters."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class ClopConfig:
    game: str = 'clop'
    workers: int = 6
    max_episode_steps: int = 18000
    eval_max_steps: int = 18000
    eval_episodes: int = 1
    # progress: leftward torso displacement / 48 per update (episode sum = distance).
    # speed_squared: clip(progress / target_speed, 0, 1)^2, QWOP humanoid+speed's movement term alone.
    reward_mode: str = 'progress'
    target_speed: float | None = None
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
        if self.reward_mode not in ('progress', 'speed_squared') or self.action_repeat != 1:
            raise ValueError('CLOP supports progress or speed_squared reward and one update per action')
        if self.reward_mode == 'speed_squared':
            if (type(self.target_speed) not in (int, float) or not math.isfinite(self.target_speed)
                    or self.target_speed <= 0):
                raise ValueError('speed_squared needs a positive finite target_speed (units per update)')
            if self.backend == 'cuda-nape':
                raise ValueError('speed_squared is applied by the CPU worker batch, not cuda-nape')
        elif self.target_speed is not None:
            raise ValueError('target_speed applies only to the speed_squared reward')
        if self.backend not in ('ruffle','direct','native','direct-cuda-controls','cuda-nape'):
            raise ValueError('CLOP backend must be ruffle, direct, native, direct-cuda-controls or cuda-nape')
        if self.math not in ('desktop', 'web'):
            raise ValueError('CLOP math must be desktop or web')
        if self.math == 'web' and self.backend not in ('direct', 'native'):
            raise ValueError('CLOP web math is available for the direct and native backends')

    def to_dict(self):
        return asdict(self)
