from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class PikachuConfig:
    game: str = 'pikachu-volleyball'
    backend: str = 'node'
    opponent: str = 'league'
    learner_side: str = 'alternate'
    serve: str = 'alternate'
    max_rally_frames: int = 1800
    initial_jitter: bool = False
    random_ball_x: bool = False
    policy_frame: str = 'canonical_left_v1'
    builtin_probability: float = .2
    latest_probability: float = .2
    snapshot_interval: int = 20
    pool_size: int = 8
    eval_opponent: str = 'duckll13'
    eval_learner_side: str = 'alternate'
    eval_episodes: int = 2
    eval_winning_score: int = 15
    eval_max_steps: int = 1800
    eval_batch_profiles: bool = False
    duckll_sampling: str = 'uniform'
    duckll_match_training: bool = False
    own_court_penalty: float = 0.0
    frame_penalty: float = 0.0

    def validate(self):
        if self.game != 'pikachu-volleyball':
            raise ValueError('Invalid Pikachu game ID')
        if self.backend not in ('node','cuda'):
            raise ValueError('Pikachu backend must be node or cuda')
        if self.backend == 'cuda' and self.opponent == 'duckll13':
            if (self.learner_side not in ('left','right') or self.eval_learner_side!=self.learner_side or self.duckll_match_training or
                    self.frame_penalty or self.own_court_penalty):
                raise ValueError('CUDA DuckLL requires same fixed training/evaluation court and sparse-reward rallies')
            if self.duckll_sampling!='cuda_mastery' or self.random_ball_x:
                raise ValueError('CUDA DuckLL requires cuda_mastery sampling and bounded original-serve starts')
        if self.opponent not in ('league','builtin','random','current_selfplay','duckll13'):
            raise ValueError('opponent must be league, builtin, random, current_selfplay or duckll13')
        if self.opponent == 'duckll13' and self.initial_jitter:
            raise ValueError('DuckLL training uses original starts; initial_jitter must be false')
        if self.duckll_sampling not in ('uniform','fixed_env_uniform','eval_elimination','curriculum','curriculum_rehearsal',
                                       'curriculum_side_rehearsal','cuda_mastery'):
            raise ValueError('Invalid DuckLL opponent sampling mode')
        if self.duckll_sampling=='cuda_mastery' and (self.backend!='cuda' or self.opponent!='duckll13'):
            raise ValueError('cuda_mastery sampling requires CUDA DuckLL')
        if self.duckll_sampling == 'eval_elimination':
            if (self.opponent != 'duckll13' or self.eval_opponent != 'duckll13' or
                    self.learner_side not in ('left','right') or
                    self.eval_learner_side != self.learner_side):
                raise ValueError('eval_elimination requires DuckLL training/evaluation on the same fixed court')
            if self.eval_episodes < 2 or self.eval_episodes % 2:
                raise ValueError('eval_elimination requires an even eval_episodes >=2 for both initial serves')
            if self.duckll_match_training:
                raise ValueError('eval_elimination currently requires single-rally training')
        if type(self.duckll_match_training) is not bool:
            raise ValueError('duckll_match_training must be boolean')
        if (isinstance(self.own_court_penalty, bool) or
                not math.isfinite(self.own_court_penalty) or self.own_court_penalty < 0):
            raise ValueError('own_court_penalty must be finite and nonnegative')
        if self.own_court_penalty and self.opponent != 'duckll13':
            raise ValueError('own_court_penalty currently requires duckll13 training')
        if (isinstance(self.frame_penalty,bool) or not math.isfinite(self.frame_penalty)
                or self.frame_penalty < 0):
            raise ValueError('frame_penalty must be finite and nonnegative')
        if self.frame_penalty and self.opponent != 'duckll13':
            raise ValueError('frame_penalty currently requires duckll13 training')
        if self.frame_penalty and self.own_court_penalty:
            raise ValueError('Choose frame_penalty or own_court_penalty, not both')
        if self.learner_side not in ('alternate','left','right'):
            raise ValueError('learner_side must be alternate, left or right')
        if self.serve not in ('alternate','random','left','right'):
            raise ValueError('serve must be alternate, random, left or right')
        if self.eval_opponent not in ('duckll13','builtin'):
            raise ValueError('eval_opponent must be duckll13 or builtin')
        if self.eval_learner_side not in ('alternate','left','right'):
            raise ValueError('eval_learner_side must be alternate, left or right')
        for name in ('max_rally_frames','snapshot_interval','pool_size','eval_episodes','eval_max_steps','eval_winning_score'):
            value = getattr(self,name)
            if name=='eval_max_steps' and value==0 and type(value) is int and self.backend=='cuda':continue
            if type(value) is not int or value < 1:
                raise ValueError(name+' must be a positive integer')
        if type(self.initial_jitter) is not bool:
            raise ValueError('initial_jitter must be boolean')
        if type(self.random_ball_x) is not bool:
            raise ValueError('random_ball_x must be boolean')
        if type(self.eval_batch_profiles) is not bool:
            raise ValueError('eval_batch_profiles must be boolean')
        if self.policy_frame != 'canonical_left_v1':
            raise ValueError('Pikachu policy_frame must be canonical_left_v1')
        probs = (self.builtin_probability, self.latest_probability)
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in probs) or sum(probs) > 1:
            raise ValueError('Invalid opponent mixture probabilities')

    def to_dict(self):
        return asdict(self)
