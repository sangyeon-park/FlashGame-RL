"""PQN defaults from Danmaku-RL; environment choices are explicit parameters."""


from dataclasses import asdict, dataclass
import math

REFERENCE_REPOSITORY = "https://github.com/sangyeon-park/Danmaku-RL"
REFERENCE_COMMIT = "84436ccce61be211cbc364fc1d7e4cd61c5acfb3"
CLEANRL_REPOSITORY = "https://github.com/vwxyzjn/cleanrl"
CLEANRL_COMMIT = "e421c2e50b81febf639fced51a69e2602593d50d"


@dataclass(frozen=True)
class PQNConfig:
    algorithm: str = "pqn"
    model: str = "mlp"
    learning_rate: float = 2.5e-4
    optimizer: str = "adamw"
    weight_decay: float = 0.0
    sigreg_lambda: float = 0.0
    sigreg_num_slices: int = 16
    sigreg_num_t: int = 8
    sigreg_t_max: float = 5.0
    gamma: float = 0.99
    start_epsilon: float = 1.0
    final_epsilon: float = 0.01
    hidden_size: int = 256
    layer_norm: bool = True  # Explicit user request; reference config uses False.
    loss_fn: str = "mse"
    max_grad_norm: float = 10.0
    num_envs: int = 128
    num_steps: int = 32
    num_minibatches: int = 32
    update_epochs: int = 2
    q_lambda: float = 0.65
    anneal_lr: bool = False
    exploration_fraction: float = 0.10
    eval_interval: int = 100
    log_interval: int = 1
    plasticity_interval: int = 10
    seed: int | None = None
    observation_dim: int = 3
    action_dim: int = 3
    qwop_completion_q_bounds: bool = False


    @property
    def batch_size(self):
        return self.num_envs * self.num_steps

    def validate(self):
        if self.algorithm != "pqn":
            raise ValueError("PQNConfig requires algorithm=pqn")
        if self.qwop_completion_q_bounds and (self.gamma != 1. or self.observation_dim != 288):
            raise ValueError('Finite QWOP Q bounds require gamma=1 and 288 observations')
        if self.optimizer not in ("adam", "adamw", "kron"):
            raise ValueError("optimizer must be adam, adamw or kron")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not math.isfinite(self.sigreg_lambda) or self.sigreg_lambda < 0:
            raise ValueError("sigreg_lambda must be finite and nonnegative")
        if self.sigreg_num_slices < 1 or self.sigreg_num_t < 2:
            raise ValueError("SIGReg requires positive slices and at least two t points")
        if not math.isfinite(self.sigreg_t_max) or self.sigreg_t_max <= 0:
            raise ValueError("sigreg_t_max must be finite and positive")
        if min(self.num_envs, self.num_steps, self.num_minibatches,
               self.update_epochs, self.hidden_size, self.plasticity_interval, self.eval_interval,
               self.observation_dim, self.action_dim) < 1:
            raise ValueError("PQN sizes must be positive")
        if self.batch_size % self.num_minibatches:
            raise ValueError("rollout batch must divide evenly into minibatches")
        if not 0 <= self.gamma <= 1 or not 0 <= self.q_lambda <= 1:
            raise ValueError("invalid discount or lambda")
        if not 0 <= self.final_epsilon <= self.start_epsilon <= 1:
            raise ValueError("invalid epsilon schedule")
        if not 0 <= self.exploration_fraction <= 1:
            raise ValueError("exploration_fraction must be between 0 and 1")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class PPOConfig:
    """CleanRL PPO objectives/rollouts with PQN optimizer and shared trunk defaults."""

    algorithm: str = "ppo"
    model: str = "mlp"
    network_architecture: str = "shared"
    optimizer: str = PQNConfig.optimizer
    learning_rate: float = PQNConfig.learning_rate
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    num_envs: int = 4
    num_steps: int = 128
    anneal_lr: bool = PQNConfig.anneal_lr
    gamma: float = .99
    gae_lambda: float = .95
    complete_episode_rollout: bool = False
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = .2
    clip_vloss: bool = True
    ent_coef: float = .01
    vf_coef: float = .5
    max_grad_norm: float = PQNConfig.max_grad_norm
    target_kl: float | None = None
    seed: int | None = 1
    torch_deterministic: bool = True
    hidden_size: int = PQNConfig.hidden_size
    layer_norm: bool = False  # PPO uses normalization only when explicitly enabled.
    eval_interval: int = 100
    log_interval: int = 1
    plasticity_interval: int = 10
    sigreg_lambda: float = 0.0
    sigreg_num_slices: int = 16
    sigreg_num_t: int = 8
    sigreg_t_max: float = 5.0
    # Exploration bonus added to the game reward (algorithms/intrinsic.py): 'none', 'rnd', 'icm' or
    # 'icm_ln' (ICM with LayerNorm on its features).
    intrinsic: str = "none"
    intrinsic_coef: float = 0.0
    observation_dim: int = 3
    action_dim: int = 3

    @property
    def batch_size(self):
        return self.num_envs * self.num_steps

    def validate(self):
        if self.intrinsic not in ("none", "rnd", "icm", "icm_ln"):
            raise ValueError("intrinsic must be none, rnd, icm or icm_ln")
        if (self.intrinsic != "none") != (math.isfinite(self.intrinsic_coef) and self.intrinsic_coef > 0):
            raise ValueError("intrinsic_coef must be positive exactly when an intrinsic bonus is selected")
        if self.intrinsic != "none" and self.complete_episode_rollout:
            raise ValueError("intrinsic bonuses support fixed rollouts only")
        if self.algorithm != "ppo" or self.optimizer not in ("adam", "adamw", "kron"):
            raise ValueError("Invalid PPO algorithm or optimizer")
        if self.network_architecture != "shared":
            raise ValueError("PPO training requires the shared actor/critic trunk")
        for name in ("learning_rate", "adam_eps", "sigreg_t_max"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("weight_decay", "sigreg_lambda", "ent_coef", "vf_coef", "max_grad_norm"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if min(self.num_envs, self.num_steps, self.num_minibatches, self.update_epochs,
               self.hidden_size, self.plasticity_interval, self.eval_interval,
               self.sigreg_num_slices, self.observation_dim, self.action_dim) < 1 or self.sigreg_num_t < 2:
            raise ValueError("PPO sizes must be positive and SIGReg needs at least two t points")
        if self.batch_size % self.num_minibatches:
            raise ValueError("rollout batch must divide evenly into minibatches")
        if self.norm_adv and self.batch_size // self.num_minibatches < 2:
            raise ValueError("PPO advantage normalization requires minibatches of at least two samples")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("invalid discount or GAE lambda")
        if type(self.complete_episode_rollout) is not bool:
            raise ValueError('complete_episode_rollout must be boolean')
        if self.complete_episode_rollout and (self.gamma != 1. or self.gae_lambda != 1. or self.anneal_lr):
            raise ValueError('Complete-episode PPO requires gamma=lambda=1 and no iteration LR annealing')
        if self.complete_episode_rollout and (self.num_steps>7500 or self.num_envs>128
                or self.observation_dim>288 or self.hidden_size>512):
            raise ValueError('Complete-episode pilot exceeds its tested bounded buffer/model capacity')
        if not math.isfinite(self.clip_coef) or not 0 < self.clip_coef < 1:
            raise ValueError("clip_coef must be between 0 and 1")
        if self.target_kl is not None and (not math.isfinite(self.target_kl) or self.target_kl <= 0):
            raise ValueError("target_kl must be finite and positive, or None")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class EnvConfig:
    # No defaults until the user resolves the environment-specific choices.
    alive_reward: float
    death_reward: float
    observation_mode: str
    physics_dtype: str
    max_episode_steps: int | None
    eval_max_steps: int | None
    eval_episodes: int
    game: str = "walk-the-stork"
    # Generic configs keep their historical value for non-QWOP resume equality.
    # qwop_env.json and the QWOP training CLI select the corrected Chrome runtime.
    qwop_backend: str = "embedded"
    qwop_workers: int = 1
    qwop_worker_mode: str = "thread"
    qwop_action_repeat: int = 1
    qwop_repeat_discount: float = 1.0
    # Defaults preserve the reward of checkpoints saved before these options.
    qwop_time_penalty: float = .01
    qwop_success_reward: float = 20.
    qwop_progress_cap: float | None = None
    qwop_reward_mode: str = "progress"
    qwop_run_head_height: float = 1.3
    qwop_run_target_speed: float = 100 / 45.530
    qwop_run_control_margin_ratio: float = 1.0
    qwop_run_speed_baseline: float = .02  # Only humanoid+speed: a + (1-a)*clip(v/V)^2.
    qwop_humanoid_time_cost: float = .06  # Subtract per physical frame, only humanoid+time.
    qwop_run_target_speed_source: str = "https://www.speedrun.com/qwop/runs/y9vk0k2m"
    qwop_run_target_speed_verified_on: str = "2026-10-13"
    qwop_run_target_speed_basis: str = "QWOP HTML5 100 Meters certified rank 1: 100m / 45.530s; design reference, not measured instantaneous COM speed"
    qwop_completion_horizon: int = 7500
    qwop_potential_scale: float = .1
    # Bounded-progress learning reward units; episode reports stay normalized.
    qwop_bounded_learning_scale: float = 1.
    # None uses state.py; saved runs record the exact input selection/order.
    qwop_observation_features: tuple[str, ...] | None = None


    @property
    def qwop_reward_options(self):
        return dict(time_penalty=self.qwop_time_penalty,
                    success_reward=self.qwop_success_reward,progress_cap=self.qwop_progress_cap,
                    mode=self.qwop_reward_mode,horizon_frames=self.qwop_completion_horizon,
                    potential_scale=self.qwop_potential_scale,
                    run_head_height=self.qwop_run_head_height,
                    run_target_speed=self.qwop_run_target_speed,
                    run_control_margin_ratio=self.qwop_run_control_margin_ratio,
                    run_speed_baseline=self.qwop_run_speed_baseline,
                    humanoid_time_cost=self.qwop_humanoid_time_cost)

    @property
    def humanoid_reward(self):
        return self.game == 'qwop' and self.qwop_reward_mode in ('run','humanoid','humanoid+time','humanoid+speed')

    @property
    def humanoid_reward_name(self):
        if self.qwop_reward_mode == 'humanoid+speed': return 'humanoid+speed'
        return 'humanoid+time' if self.qwop_reward_mode == 'humanoid+time' else 'humanoid'

    @property
    def finite_qwop_task(self):
        return self.completion_time_objective or self.humanoid_reward

    @property
    def qwop_run_reward_definition(self):
        cost = self.qwop_humanoid_time_cost if self.qwop_reward_mode == 'humanoid+time' else 0.
        return dict(mode=self.qwop_reward_mode, name=self.humanoid_reward_name,
            formula='height * upright * control * move - time_cost_per_frame',
            head_height_m=self.qwop_run_head_height, head_height_basis='head body COM above floor collision surface',
            height_margin='H/4', height_value_at_margin=.1, upright='-sin(torso angle)', upright_threshold=.9,
            target_speed_mps=self.qwop_run_target_speed, speed_basis='12-body mass-weighted COM, native vx * .04 * 30 / 10',
            target_speed_source=self.qwop_run_target_speed_source,
            target_speed_verified_on=self.qwop_run_target_speed_verified_on,
            target_speed_reference=self.qwop_run_target_speed_basis,
            control='actual m_motorForce / cached native maxMotorTorque; two shoulders, hips, knees',
            control_margin_ratio=self.qwop_run_control_margin_ratio, control_range=[.8,1.],
            move=(('.02 + .98*clip(v/V,0,1)^2' if self.qwop_run_speed_baseline == .02
                   else f'{self.qwop_run_speed_baseline:.17g} + {1-self.qwop_run_speed_baseline:.17g}*clip(v/V,0,1)^2') if self.qwop_reward_mode == 'humanoid+speed'
                  else '(1 + 5*clip(v/V,0,1))/6'), frame_reward_range=[-cost,1.-cost],
            horizon_frames=self.qwop_completion_horizon, timeout_bootstrap=False,
            terminal_settlement=False, progress_reward=False, time_cost_per_frame=cost,
            clean_landing_terminal_bonus=0., failure_terminal_cost=0.,
            best_criterion='max_mean_episode_return',
            reference_implementation='https://github.com/carlosferrazza/humanoid-bench/blob/main/humanoid_bench/envs/basic_locomotion_envs.py')

    @property
    def completion_time_objective(self):
        return self.game == 'qwop' and self.qwop_reward_mode in ('completion_time','completion_distance','bounded_progress','completion_priority','landing_dense')

    def learning_terminated(self, terminated, truncated):
        # Keep native reporting flags; the finite learning task ends at its deadline.
        return terminated | truncated if self.finite_qwop_task else terminated

    def validate_training_objective(self, config):
        if self.game=='qwop':
            from envs.qwop.html.state import observation_dim, is_native_layout
            if config.algorithm in ('sac','flashsac_discrete','fasttd3_keys') and observation_dim(self.qwop_observation_features)!=config.observation_dim:
                raise ValueError('Replay preset dimensions differ from state.py; provide a compatible model/config or use PPO/PQN')
            if not is_native_layout(self.qwop_observation_features) and getattr(config,'qwop_completion_q_bounds',False):
                raise ValueError('Legacy bounded Q output requires the native state layout; use ordinary Q output for edited state.py')
        if self.game=='qwop' and self.qwop_reward_mode in ('completion_distance','bounded_progress','completion_priority','landing_dense') and (
                getattr(config,'qwop_completion_q_bounds',False)):
            raise ValueError('Normalized completion/distance objective requires ordinary linear output')
        if getattr(config,'qwop_completion_q_bounds',False) and (
                not self.completion_time_objective or self.qwop_potential_scale != 1.
                or self.max_episode_steps != self.qwop_completion_horizon
                or self.eval_max_steps != self.qwop_completion_horizon):
            raise ValueError('Finite QWOP Q bounds require completion_time with potential_scale=1')
        # The unshaped finite reward supports the user's discounted PQN trial.
        # Legacy Phi(next)-Phi(current) shaping is invariant only at gamma=1.
        # completion_distance explicitly retains its frame rewards and terminal
        # settlement for discounted trials. Only the undiscounted episode sum
        # equals the normalized target; no shaping-invariance claim is made.
        if (self.completion_time_objective and self.qwop_reward_mode not in ('completion_distance','bounded_progress','completion_priority','landing_dense')
                and self.qwop_potential_scale > 0 and config.gamma != 1.):
            raise ValueError('QWOP completion-time potential shaping requires gamma=1; set potential_scale=0 for discounted training')
        if getattr(config,'complete_episode_rollout',False) and (
                not self.finite_qwop_task or self.qwop_action_repeat != 1
                or config.num_steps != self.qwop_completion_horizon
                or self.max_episode_steps != self.qwop_completion_horizon):
            raise ValueError('Complete episodes require finite QWOP completion task, repeat1, and rollout capacity equal to the episode horizon')

    @property
    def observation_divisor(self):
        if self.game in ("struggling", "qwop"):
            return 1.
        return {"divide_100": 100., "divide_2000": 2000.}[self.observation_mode]

    def validate(self):
        if (type(self.qwop_run_speed_baseline) not in (int,float)
                or not math.isfinite(self.qwop_run_speed_baseline)
                or not 0 <= self.qwop_run_speed_baseline <= 1):
            raise ValueError('qwop_run_speed_baseline must be finite and within [0,1]')
        if self.qwop_run_speed_baseline != .02 and self.qwop_reward_mode != 'humanoid+speed':
            raise ValueError('Custom speed baseline requires humanoid+speed')
        for name in ('qwop_run_head_height','qwop_run_target_speed','qwop_run_control_margin_ratio'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.qwop_observation_features is not None and (
                not isinstance(self.qwop_observation_features, (tuple, list))
                or not self.qwop_observation_features
                or any(not isinstance(name, str) for name in self.qwop_observation_features)
                or len(set(self.qwop_observation_features)) != len(self.qwop_observation_features)):
            raise ValueError('QWOP observation features must be a nonempty unique sequence of names')
        if not math.isfinite(self.qwop_bounded_learning_scale) or self.qwop_bounded_learning_scale <= 0:
            raise ValueError('Bounded-progress learning scale must be finite and positive')
        if self.qwop_bounded_learning_scale != 1. and self.qwop_reward_mode != 'bounded_progress':
            raise ValueError('Learning reward scale is only supported for bounded_progress')
        if type(self.qwop_humanoid_time_cost) not in (int,float) or not math.isfinite(self.qwop_humanoid_time_cost) or self.qwop_humanoid_time_cost < 0:
            raise ValueError('qwop_humanoid_time_cost must be finite and nonnegative')
        if self.qwop_reward_mode not in ('run','humanoid','humanoid+time','humanoid+speed','progress','completion_time','completion_distance','bounded_progress','completion_priority','landing_dense'):
            raise ValueError('Invalid QWOP reward mode')
        if self.qwop_reward_mode in ('completion_distance','bounded_progress','completion_priority','landing_dense') and (self.game!='qwop'
                or self.qwop_backend!='chrome' or self.qwop_action_repeat!=1
                or self.qwop_completion_horizon!=7500 or self.max_episode_steps!=7500
                or self.eval_max_steps!=7500 or self.qwop_potential_scale!=1.):
            raise ValueError('Normalized completion/distance requires Chrome, repeat1, horizon7500 and scale1')
        if self.qwop_reward_mode=='landing_dense' and (
                self.qwop_time_penalty!=.01 or self.qwop_success_reward!=20.
                or self.death_reward!=-5. or self.qwop_progress_cap!=150.):
            raise ValueError('Landing dense requires time .01, clean20, failure5, cap150')
        if self.qwop_reward_mode=='completion_priority' and (
                self.qwop_time_penalty!=.02 or self.qwop_success_reward!=100.
                or self.death_reward!=-50. or self.qwop_progress_cap!=100.):
            raise ValueError('Completion priority requires time .02, clean100, failure50, cap100')
        if type(self.qwop_completion_horizon) is not int or self.qwop_completion_horizon < 1:
            raise ValueError('QWOP completion horizon must be a positive integer')
        if not math.isfinite(self.qwop_potential_scale) or self.qwop_potential_scale < 0:
            raise ValueError('QWOP potential scale must be finite and nonnegative')
        if self.finite_qwop_task:
            if self.max_episode_steps is None or not 1 <= self.max_episode_steps <= self.qwop_completion_horizon:
                raise ValueError('Completion-time task requires an episode limit within its horizon')
            if self.eval_max_steps is None or not 1 <= self.eval_max_steps <= self.qwop_completion_horizon:
                raise ValueError('Completion-time task requires an evaluation limit within its horizon')
            if self.completion_time_objective and self.qwop_repeat_discount != 1.:
                raise ValueError('Completion-time rewards require undiscounted action repeats')
        if not math.isfinite(self.qwop_time_penalty) or self.qwop_time_penalty < 0:
            raise ValueError('QWOP time penalty must be finite and nonnegative')
        if not math.isfinite(self.qwop_success_reward) or self.qwop_success_reward < 0:
            raise ValueError('QWOP success reward must be finite and nonnegative')
        if self.qwop_progress_cap is not None and (not math.isfinite(self.qwop_progress_cap) or self.qwop_progress_cap <= 0):
            raise ValueError('QWOP progress cap must be finite and positive')
        if self.game not in ("walk-the-stork", "struggling", "qwop"):
            raise ValueError("unknown game")
        if self.qwop_backend not in ("chrome", "embedded", "node"):
            raise ValueError("invalid QWOP backend")
        if type(self.qwop_workers) is not int or self.qwop_workers < 1:
            raise ValueError("qwop_workers must be a positive integer")
        if self.qwop_worker_mode not in ("thread", "process"):
            raise ValueError("qwop_worker_mode must be thread or process")
        if self.qwop_worker_mode == "process" and (self.game != "qwop" or self.qwop_backend != "chrome"):
            raise ValueError("QWOP process workers require the Chrome backend")
        if type(self.qwop_action_repeat) is not int or self.qwop_action_repeat not in (1,2):
            raise ValueError("qwop_action_repeat must be 1 or 2")
        if self.qwop_action_repeat != 1 and (self.game != 'qwop' or self.qwop_backend != 'chrome'):
            raise ValueError("QWOP action repeat requires the Chrome backend")
        if not math.isfinite(self.qwop_repeat_discount) or not 0 <= self.qwop_repeat_discount <= 1:
            raise ValueError("qwop_repeat_discount must be finite and in [0,1]")
        if self.qwop_workers != 1 and (self.game != "qwop" or self.qwop_backend != "chrome"):
            raise ValueError("QWOP workers require the Chrome backend")
        if self.observation_mode not in ("divide_100", "divide_2000"):
            raise ValueError("unsupported observation scale")
        if self.physics_dtype not in ("float32", "float64"):
            raise ValueError("invalid physics precision")
        if self.game == "qwop" and self.physics_dtype != "float64":
            raise ValueError("Original QWOP JavaScript physics requires float64")
        if self.max_episode_steps is not None and self.max_episode_steps < 1:
            raise ValueError("invalid episode limit")
        if (self.eval_max_steps is not None and self.eval_max_steps < 1) or self.eval_episodes < 1:
            raise ValueError("invalid evaluation budget")

    def to_dict(self):
        result = asdict(self)
        if self.qwop_run_speed_baseline == .02:
            result.pop('qwop_run_speed_baseline')  # Missing means the historical .02.
        if not self.humanoid_reward:
            for name in tuple(result):
                if name.startswith('qwop_run_'): result.pop(name)
        if self.qwop_reward_mode != 'humanoid+time':
            result.pop('qwop_humanoid_time_cost')
        if self.game == 'qwop':
            from envs.qwop.html.state import feature_names
            result['qwop_observation_features'] = list(feature_names(features=self.qwop_observation_features))
        else:
            result.pop('qwop_observation_features')
        return result
