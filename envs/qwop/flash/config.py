"""Flash task configuration; learner settings remain the HTML5 record's settings."""
from dataclasses import asdict, dataclass
import math
from envs.qwop.html.state import FEATURES


@dataclass(frozen=True)
class FlashConfig:
    game: str = 'qwop/flash'
    workers: int = 6
    max_episode_steps: int = 7500
    eval_max_steps: int = 7500
    eval_episodes: int = 1
    qwop_observation_features: tuple = FEATURES
    reward_mode: str = 'humanoid+speed'
    head_height: float = 1.3
    target_speed: float = 3.0
    speed_baseline: float = 0.0
    control_margin_ratio: float = 1.0
    action_repeat: int = 1
    simulation_dtype: str = 'ActionScript Number (binary64)'
    runtime: str = 'Ruffle 0.6.0-stable; original SWF Box2D bytecode'
    backend: str = 'ruffle'
    policy_encoding: str = 'html5_motor_scale_v1'

    @classmethod
    def from_dict(cls, values):
        """Unversioned saved configs used the raw policy input ABI."""
        values = dict(values)
        if values.get('game') == 'qwop-flash':
            values['game'] = 'qwop/flash'  # Configs saved before QWOP versions were merged into one game.
        values.setdefault('policy_encoding', 'raw_v0')
        return cls(**values)

    def validate(self):
        if self.game != 'qwop/flash':
            raise ValueError('FlashConfig requires game qwop, version flash')
        if self.backend not in ('ruffle','direct'):
            raise ValueError('Flash backend must be ruffle or direct')
        if self.policy_encoding not in ('raw_v0', 'html5_motor_scale_v1'):
            raise ValueError('Unsupported Flash policy encoding')
        if min(self.workers,self.max_episode_steps,self.eval_max_steps,self.eval_episodes) < 1:
            raise ValueError('Workers, episode limits and evaluation count must be positive')
        if (self.reward_mode,self.head_height,self.speed_baseline,
            self.control_margin_ratio,self.action_repeat) != ('humanoid+speed',1.3,0.0,1.0,1):
            raise ValueError('This bridge implements the HTML5 record reward shape only')
        if not math.isfinite(self.target_speed) or self.target_speed <= 0:
            raise ValueError('target_speed must be finite and positive')
        if self.backend == 'ruffle' and self.target_speed != 3.0:
            raise ValueError('The compiled Ruffle reward supports target_speed=3.0 only')
        from envs.qwop.html.state import NATIVE_FEATURES
        if len(set(self.qwop_observation_features)) != len(self.qwop_observation_features):
            raise ValueError('Observation features must be unique')
        if not set(self.qwop_observation_features) <= set(NATIVE_FEATURES):
            raise ValueError('Unsupported Flash observation feature')

    def to_dict(self):
        return asdict(self)
