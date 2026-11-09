"""Dad 'n Me task settings, independent of learner hyperparameters."""
from dataclasses import asdict, dataclass
import math


V5_OPTIONS = ('combo_rotation_bonus', 'combo_rotation', 'combo_min_damage', 'combo_window', 'combo_length_weight',
              'combo_clear_bonus', 'combo_boss_scale', 'combo_boss_hurt', 'combo_prefix_bonus', 'combo_prefix_ladder',
              'combo_juggle_start')


@dataclass(frozen=True)
class DadConfig:
    game: str = 'dadnme'
    workers: int = 6
    # Decisions per episode; each decision holds its key combination for `action_repeat` frames (45 fps).
    max_episode_steps: int = 20000
    eval_max_steps: int = 20000
    eval_episodes: int = 2
    action_repeat: int = 2
    # cpu: Node reference; native: shared C++ host engine; cuda: same C++ source on GPU.
    backend: str = 'native'
    seed: int = 1
    reward_mode: str = 'base_v1'
    combo_budget: float = 3.0
    combo_decay: float = 0.5
    # combo_v3: bonus per recognised chain = scale * chain damage * (1 - that family's share of
    # the last ~window hp of player damage). The base damage reward is 0.005 per hp.
    combo_scale: float = 0.0025
    combo_window: float = 400.0
    # combo_v4: the first chain (>= min_damage hp) of a family in each checkpoint section earns
    # section_bonus * section_decay^(earlier sections credited to that family); at most section_cap
    # families per section. Independent of damage dealt; a kill is worth 0.25.
    combo_section_bonus: float = 0.5
    combo_section_decay: float = 0.75
    combo_section_cap: int = 3
    combo_min_damage: float = 10.0
    # combo_v5: every chain (>= min_damage hp) earns rotation_bonus * min(gap, rotation) / rotation, where gap
    # counts the qualifying chains since that family's previous chain (rotation for its first). Repeating one
    # family earns rotation_bonus/rotation per chain; rotating all nine earns the full bonus every chain.
    combo_rotation_bonus: float = 2.0
    combo_rotation: int = 9
    # > 0: multiply by max(1, length_weight * matched pattern length) so long combos are not split for bonus.
    combo_length_weight: float = 0.0
    # combo_v5: extra base reward on clearing the level (the game reward already gives 5).
    combo_clear_bonus: float = 0.0
    # combo_v5: bonus multiplier while a boss is alive (0: no combo bonus for prolonging the boss fight).
    combo_boss_scale: float = 1.0
    # combo_v5: penalty per full health bar lost while a boss is alive.
    combo_boss_hurt: float = 0.0
    # combo_v5: partial credit (fraction of the bonus) for landing a juggle or knife-loop opening.
    combo_prefix_bonus: float = 0.0
    # combo_v5: openings one input deeper earn twice the credit and finished 7-input combos keep it.
    combo_prefix_ladder: bool = False
    # combo_v5 with the ladder: four landed As open a juggle at half credit (even before any family matches).
    combo_juggle_start: bool = False
    # combo_v5: one mid-training change of the options above, e.g. {'step': 16000768, 'combo_length_weight': 0.5}.
    # Episodes that start at or after `step` training transitions use the new values (same run, same weights).
    combo_stage: dict = None
    # Show a reachable spring horse that still hides a kid as an enemy slot, and reward each
    # punch on it like 20 hp of enemy damage (checkpoint 1 needs that kid). Native only.
    horse_enemy: bool = False

    @property
    def observation_dim(self):
        from games.dadnme.combo_reward import FEATURES
        return 256 + FEATURES[self.reward_mode]

    @classmethod
    def from_dict(cls, values):
        return cls(**dict(values))

    def validate(self):
        if self.game != 'dadnme':
            raise ValueError('DadConfig requires game=dadnme')
        for name in ('workers', 'max_episode_steps', 'eval_max_steps', 'eval_episodes', 'action_repeat'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.reward_mode not in ('base_v1', 'combo_v2', 'combo_v3', 'combo_v4', 'combo_v5'):
            raise ValueError('Unknown Dad n Me reward mode')
        if self.reward_mode != 'base_v1' and self.backend != 'native':
            raise ValueError(f'{self.reward_mode} currently requires the validated native backend')
        from games.dadnme.combo_reward import ComboRewardConfig
        ComboRewardConfig(self.combo_budget, self.combo_decay)
        if not math.isfinite(self.combo_scale) or self.combo_scale < 0:
            raise ValueError('combo_scale must be finite and nonnegative')
        if not math.isfinite(self.combo_window) or self.combo_window <= 0:
            raise ValueError('combo_window must be finite and positive')
        if not math.isfinite(self.combo_section_bonus) or self.combo_section_bonus < 0:
            raise ValueError('combo_section_bonus must be finite and nonnegative')
        if not 0 <= self.combo_section_decay <= 1:
            raise ValueError('combo_section_decay must be in [0, 1]')
        if type(self.combo_section_cap) is not int or not 1 <= self.combo_section_cap <= 9:
            raise ValueError('combo_section_cap must be an integer in 1..9')
        if not math.isfinite(self.combo_min_damage) or self.combo_min_damage < 0:
            raise ValueError('combo_min_damage must be finite and nonnegative')
        if not math.isfinite(self.combo_rotation_bonus) or self.combo_rotation_bonus < 0:
            raise ValueError('combo_rotation_bonus must be finite and nonnegative')
        if type(self.combo_rotation) is not int or self.combo_rotation < 1:
            raise ValueError('combo_rotation must be a positive integer')
        if not math.isfinite(self.combo_length_weight) or self.combo_length_weight < 0:
            raise ValueError('combo_length_weight must be finite and nonnegative')
        if not math.isfinite(self.combo_clear_bonus) or self.combo_clear_bonus < 0:
            raise ValueError('combo_clear_bonus must be finite and nonnegative')
        if not math.isfinite(self.combo_boss_scale) or self.combo_boss_scale < 0:
            raise ValueError('combo_boss_scale must be finite and nonnegative')
        if not math.isfinite(self.combo_boss_hurt) or self.combo_boss_hurt < 0:
            raise ValueError('combo_boss_hurt must be finite and nonnegative')
        if not math.isfinite(self.combo_prefix_bonus) or self.combo_prefix_bonus < 0:
            raise ValueError('combo_prefix_bonus must be finite and nonnegative')
        if self.combo_stage is not None:
            stage = dict(self.combo_stage)
            if self.reward_mode != 'combo_v5':
                raise ValueError('combo_stage requires combo_v5')
            step = stage.pop('step', None)
            if type(step) is not int or step < 1:
                raise ValueError('combo_stage needs a positive integer step')
            unknown = set(stage) - set(V5_OPTIONS)
            if not stage or unknown:
                raise ValueError(f'combo_stage must change combo_v5 options only: {sorted(unknown)}')
            from dataclasses import replace
            replace(self, combo_stage=None, **stage).validate()
        if self.horse_enemy and self.backend != 'native':
            raise ValueError('horse_enemy currently requires the native backend')
        if self.backend not in ('cpu', 'native', 'cuda'):
            raise ValueError('Dad n Me backend must be cpu, native, or cuda')

    def to_dict(self):
        return asdict(self)
