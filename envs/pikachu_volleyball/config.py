from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class PikachuConfig:
    game: str = 'pikachu-volleyball'
    opponent: str = 'league'
    learner_side: str = 'alternate'
    serve: str = 'alternate'
    max_rally_frames: int = 1800
    initial_jitter: bool = False
    policy_frame: str = 'canonical_left_v1'
    builtin_probability: float = .2
    latest_probability: float = .2
    snapshot_interval: int = 20
    pool_size: int = 8
    eval_opponent: str = 'duckll13'
    eval_episodes: int = 2
    eval_winning_score: int = 15
    eval_max_steps: int = 1800
    eval_batch_profiles: bool = False
    duckll_sampling: str = 'uniform'
    duckll_match_training: bool = False

    def validate(self):
        if self.game != 'pikachu-volleyball':
            raise ValueError('Invalid Pikachu game ID')
        if self.opponent not in ('league','builtin','random','current_selfplay','duckll13'):
            raise ValueError('opponent must be league, builtin, random, current_selfplay or duckll13')
        if self.opponent == 'duckll13' and self.initial_jitter:
            raise ValueError('DuckLL training uses original starts; initial_jitter must be false')
        if self.duckll_sampling not in ('uniform','curriculum','curriculum_rehearsal',
                                       'curriculum_side_rehearsal'):
            raise ValueError('Invalid DuckLL opponent sampling mode')
        if type(self.duckll_match_training) is not bool:
            raise ValueError('duckll_match_training must be boolean')
        if self.learner_side not in ('alternate','left','right'):
            raise ValueError('learner_side must be alternate, left or right')
        if self.serve not in ('alternate','random','left','right'):
            raise ValueError('serve must be alternate, random, left or right')
        if self.eval_opponent not in ('duckll13','builtin'):
            raise ValueError('eval_opponent must be duckll13 or builtin')
        for name in ('max_rally_frames','snapshot_interval','pool_size','eval_episodes','eval_max_steps','eval_winning_score'):
            value = getattr(self,name)
            if type(value) is not int or value < 1:
                raise ValueError(name+' must be a positive integer')
        if type(self.initial_jitter) is not bool:
            raise ValueError('initial_jitter must be boolean')
        if type(self.eval_batch_profiles) is not bool:
            raise ValueError('eval_batch_profiles must be boolean')
        if self.policy_frame != 'canonical_left_v1':
            raise ValueError('Pikachu policy_frame must be canonical_left_v1')
        probs = (self.builtin_probability, self.latest_probability)
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in probs) or sum(probs) > 1:
            raise ValueError('Invalid opponent mixture probabilities')

    def to_dict(self):
        return asdict(self)
