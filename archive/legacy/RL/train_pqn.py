"""Train PQN or CleanRL-style PPO using common batched physics/logging."""

import argparse
import copy
import hashlib
import json
import importlib.metadata
import os
import platform
import random
import math
import sys
import time
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .agent import PQNAgent, linear_schedule
from .config import (EnvConfig, PQNConfig, PPOConfig, REFERENCE_COMMIT,
                     REFERENCE_REPOSITORY, CLEANRL_COMMIT, CLEANRL_REPOSITORY)
from .ppo_agent import PPOAgent
from .env import VectorStorkEnv, observations
from .physics import transition
from .plasticity import measure_plasticity
from .optimizers import print_optimizer_notice
from .sigreg import SIGREG_COMMIT, SIGREG_PAPER, SIGREG_REPOSITORY
from .tensorboard_logging import evaluation_tags, training_tags, prepare_training_row, log_scalars
from .training_summary import format_training_summary

ROOT = Path(__file__).resolve().parent


def resolve_output(output, game, algorithm, resume=None):
    """Group managed runs by game; retain explicitly supplied external paths."""
    if output is None:
        if resume is not None:
            return Path(resume).parent
        return ROOT / "results" / game / f"{algorithm}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output = Path(output)
    if output.resolve().parent == (ROOT / "results").resolve():
        name = output.name.removeprefix(f"{game}_")
        return output.parent / game / name
    return output


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")
    # Windows readers may briefly omit FILE_SHARE_DELETE while polling status.
    for attempt in range(12):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(.01 * 2**attempt, .25))


def set_seed(seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, env_config, random_policy=False):
    if env_config.game == "qwop":
        from .qwop import evaluate_qwop
        return evaluate_qwop(model, env_config, random_policy)
    if env_config.game == "struggling":
        from .struggling import evaluate_struggling
        return evaluate_struggling(model, env_config, random_policy)
    # Batch size one is measured on CPU; no OS input/rendering is involved.
    policy = copy.deepcopy(model).cpu().eval() if model is not None else None
    dtype = getattr(torch, env_config.physics_dtype)
    state = torch.tensor([[0., 1., 1.]], dtype=dtype)
    xx = xs = 0.
    frames = safe_frames = 0
    total_reward = 0.
    minimum_margin = 95.
    v_min = v_max = 1.
    action_counts = [0, 0, 0]
    started = time.perf_counter()
    while True:
        action = (int(torch.randint(0, 3, ()).item()) if random_policy
                  else int(policy(observations(state, env_config.observation_divisor))
                           .argmax(dim=1).item()))
        action_counts[action] += 1
        xx += xs
        xs = state[0, 2].item() * 3.
        state, terminated = transition(state, torch.tensor([action]))
        frames += 1
        dead = terminated.item()
        total_reward += env_config.death_reward if dead else env_config.alive_reward
        b = state[0, 0].item()
        velocity = state[0, 1].item()
        v_min = min(v_min, velocity)
        v_max = max(v_max, velocity)
        if not dead and -110 <= b <= 80:
            safe_frames += 1
            minimum_margin = min(minimum_margin, b+110., 80.-b)
        capped = (env_config.eval_max_steps is not None
                  and frames >= env_config.eval_max_steps and not dead)
        if dead or capped:
            break
    probabilities = np.array(action_counts)/frames
    nonzero = probabilities[probabilities > 0]
    return dict(frames=frames, safe_frames=safe_frames, q=state[0, 2].item(),
        distance_m=int(xx/550.*3.), score=int(xx/550.*3.), ep_return=total_reward,
        minimum_safe_margin=minimum_margin, terminated=bool(dead),
        v_min=v_min, v_max=v_max, v_abs_max=max(abs(v_min), abs(v_max)),
        truncated=bool(capped), action_counts=action_counts,
        action_entropy=float(-(nonzero*np.log(nonzero)).sum()),
        elapsed_seconds=time.perf_counter()-started,
        scope="single model-only episode from original start; no SWF playback")


@torch.no_grad()
def evaluate_random_baseline(env_config, episodes=100, seed=10001):
    """Average complete random-policy episodes, isolated from the training RNG."""
    started = time.perf_counter()
    if env_config.game == "qwop":
        from .qwop import evaluate_qwop
        metrics = evaluate_qwop(None, replace(env_config, eval_episodes=episodes), True, seed)
        mean_return = metrics["ep_return"]
    elif env_config.game == "struggling":
        from .struggling import evaluate_struggling
        metrics = evaluate_struggling(None, replace(env_config, eval_episodes=episodes), True, seed)
        mean_return = metrics["ep_return"]
    else:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            mean_return = float(np.mean([evaluate(None, env_config, True)["ep_return"]
                                         for _ in range(episodes)]))
    return dict(ep_return=mean_return, evaluation_episodes=episodes, evaluation_seed=seed,
                elapsed_seconds=time.perf_counter()-started)


def save_checkpoint(path, agent, config, env_config, global_step, iteration, metrics, training_state=None):
    torch.save(dict(algorithm=config.algorithm, model_state_dict=agent.model.state_dict(),
        optimizer_state_dict=agent.optimizer.state_dict(),
        config=config.to_dict(), env_config=env_config.to_dict(),
        global_step=global_step, iteration=iteration, eval=metrics,
        reference_commit=CLEANRL_COMMIT if config.algorithm == "ppo" else REFERENCE_COMMIT,
        scope=(f"QWOP {env_config.qwop_backend}, original float64 Box2D and corrected atlas geometry" if env_config.game == "qwop"
               else "rendering-free SWF-equation training; not an engine record"),
        training_state=training_state), path)


def train(config, env_config, total_timesteps, output, run_kind, device, resume=None, baseline_episodes=100,
          timestep_unit='decisions', evaluation_frame_interval=None, plasticity_frame_interval=None,
          prepared_output=False, model_initialization=None):
    # Startup/baseline errors used to occur outside the rollout loop's finally,
    # retaining the environment and its browsers until interpreter exit.
    with ExitStack() as cleanup:
        return _train(config,env_config,total_timesteps,output,run_kind,device,
            resume=resume,baseline_episodes=baseline_episodes,timestep_unit=timestep_unit,
            evaluation_frame_interval=evaluation_frame_interval,
            plasticity_frame_interval=plasticity_frame_interval,prepared_output=prepared_output,
            model_initialization=model_initialization,
            _cleanup=cleanup)


def _train(config, env_config, total_timesteps, output, run_kind, device, resume=None, baseline_episodes=100,
          timestep_unit='decisions', evaluation_frame_interval=None, plasticity_frame_interval=None,
          prepared_output=False, _cleanup=None, model_initialization=None):
    from torch.utils.tensorboard import SummaryWriter

    config.validate()
    env_config.validate()
    env_config.validate_training_objective(config)
    if model_initialization is not None:
        if resume is not None or config.algorithm!='ppo' or not env_config.completion_time_objective:
            raise ValueError('Completed-policy transfer requires a new completion-time PPO run without resume')
    if env_config.curriculum_objective and (resume is not None or model_initialization is not None):
        raise ValueError('Curriculum training is from scratch only')
    if timestep_unit not in ('decisions','frames'):
        raise ValueError('timestep_unit must be decisions or frames')
    frame_budget = timestep_unit == 'frames'
    complete_episodes=getattr(config,'complete_episode_rollout',False)
    if complete_episodes and (resume is not None or not frame_budget or torch.device(device).type!='cpu'):
        raise ValueError('Complete-episode pilot requires new CPU training with a physical-frame budget')
    if (frame_budget or env_config.qwop_action_repeat > 1) and (env_config.game!='qwop' or config.algorithm!='ppo'):
        raise ValueError('Physical frame budgets and action repetition currently support QWOP PPO only')
    if env_config.qwop_action_repeat > 1:
        env_config=replace(env_config,qwop_repeat_discount=config.gamma)
    for interval in (evaluation_frame_interval,plasticity_frame_interval):
        if interval is not None and (not frame_budget or interval < 1):
            raise ValueError('Frame intervals require a positive physical frame budget')
    if baseline_episodes < 1:
        raise ValueError("baseline_episodes must be positive")
    if env_config.game == "struggling":
        from .struggling import VectorStrugglingEnv
        config = replace(config, observation_dim=VectorStrugglingEnv.observation_dim,
                         action_dim=VectorStrugglingEnv.action_dim)
    elif env_config.game == "qwop":
        from .qwop import VectorQWOPEnv
        config = replace(config, observation_dim=289 if env_config.curriculum_objective else VectorQWOPEnv.observation_dim,
                         action_dim=VectorQWOPEnv.action_dim)
    if total_timesteps < config.batch_size:
        raise ValueError("total_timesteps must contain at least one rollout")
    nominal_batch = config.batch_size*(env_config.qwop_action_repeat if frame_budget else 1)
    nominal_iterations = total_timesteps//nominal_batch
    effective_total = total_timesteps if complete_episodes else nominal_iterations*nominal_batch
    if nominal_iterations < 1:
        raise ValueError('total_timesteps must contain at least one complete physical rollout')
    # Repeats stop early at terminal frames. Continue complete batches until the
    # actual frame count reaches the common target; overshoot is < nominal_batch.
    iterations = (math.ceil(effective_total/config.num_envs) if complete_episodes else
                  math.ceil(effective_total/config.batch_size) if frame_budget else nominal_iterations)
    checkpoint = None
    previous_status = None
    start_iteration = 0
    if resume is not None:
        if Path(resume).resolve().parent != output.resolve():
            raise ValueError("Resume checkpoint must belong to the specified output directory")
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        if (checkpoint['env_config'].get('game') == 'qwop'
                and 'qwop_backend' not in checkpoint['env_config']):
            raise ValueError('Legacy QWOP checkpoints used incorrect atlas frame order; '
                             'evaluate them on the corrected engine, but start a new training run')
        saved_env = EnvConfig(**checkpoint['env_config']).to_dict()
        saved_config=dict(checkpoint['config'])
        if config.algorithm=='ppo':
            saved_config.setdefault('complete_episode_rollout',False)
        if saved_config != config.to_dict() or saved_env != env_config.to_dict():
            raise ValueError("Resume configuration must exactly match the saved run")
        if not frame_budget and checkpoint["global_step"] % config.batch_size:
            raise ValueError("Resume requires a completed rollout boundary")
        start_iteration = checkpoint['iteration'] if frame_budget else checkpoint["global_step"] // config.batch_size
        if start_iteration >= iterations:
            raise ValueError("Resume checkpoint has already reached the requested steps")
        previous_status = checkpoint.get("training_state")
        if previous_status is None:
            previous_status = json.loads((output/"status.json").read_text(encoding="utf-8"))
    else:
        if prepared_output:
            if not output.is_dir() or {p.name for p in output.iterdir()} != {'run_support'}:
                raise ValueError('Prepared run directory must contain only run_support')
        else:
            output.mkdir(parents=True, exist_ok=False)
    set_seed(config.seed)
    is_ppo = config.algorithm == "ppo"
    label = config.algorithm.upper()
    if is_ppo:
        torch.backends.cudnn.deterministic = config.torch_deterministic
    agent = (PPOAgent if is_ppo else PQNAgent)(config, device)
    transfer_provenance=None
    if model_initialization is not None:
        from .qwop_transfer import initialize_model
        transfer_provenance=initialize_model(agent,model_initialization)
    if checkpoint is not None:
        agent.model.load_state_dict(checkpoint["model_state_dict"])
        agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    plasticity_rng = np.random.default_rng(torch.initial_seed() ^ 0x504C4153544943)
    env_class = (VectorStrugglingEnv if env_config.game == "struggling" else
                 VectorQWOPEnv if env_config.game == "qwop" else VectorStorkEnv)
    env = env_class(
        config.num_envs, env_config, device)
    if _cleanup is not None and hasattr(env,'close'):
        _cleanup.callback(env.close)
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in ROOT.glob("*.py")}
    metadata = dict(algorithm=config.algorithm, run_kind=run_kind, config=config.to_dict(),
        env_config=env_config.to_dict(), requested_total_timesteps=total_timesteps,
        total_timesteps=effective_total, total_iterations=nominal_iterations,maximum_iterations=iterations,
        timestep_unit=timestep_unit,nominal_rollout_physical_frames=nominal_batch,
        rollout_accounting=('All first episodes including failures/timeouts; capacity is an upper bound, only valid transitions count. Full final batch may overshoot the physical-frame goal by less than capacity.'
                            if complete_episodes else 'Fixed rollout batch'),
        evaluation_frame_interval=evaluation_frame_interval,plasticity_frame_interval=plasticity_frame_interval,
        reference_repository=CLEANRL_REPOSITORY if is_ppo else REFERENCE_REPOSITORY,
        reference_commit=CLEANRL_COMMIT if is_ppo else REFERENCE_COMMIT,
        device=device, torch_version=torch.__version__, numpy_version=np.__version__,
        python_version=platform.python_version(), torch_initial_seed=torch.initial_seed(),
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
        architecture=str(agent.model),
        architecture_initialization=("PyTorch trunk; curriculum Q output weight gain .01 and bias -.405465"
            if getattr(config,'qwop_curriculum_q_bounds',False) else
            "PyTorch defaults; finite Q bounds with final bias -4"
            if getattr(config,'qwop_completion_q_bounds',False) else
            "PyTorch Linear defaults and LayerNorm defaults, matching PQN"),
        parameter_count=sum(p.numel() for p in agent.model.parameters()),
        optimizer_info=dict(name=config.optimizer, learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            adam_eps=agent.optimizer.param_groups[0].get("eps"),
            decay_scope="parameters with ndim >= 2" if config.optimizer in ("adamw", "kron") else "all parameters with gradients",
            implementation={"adam": "torch.optim.Adam", "adamw": "torch.optim.AdamW", "kron": "kron_torch.Kron"}[config.optimizer],
            package_version=torch.__version__ if config.optimizer != "kron" else importlib.metadata.version("kron-torch"),
            execution="eager" if config.optimizer != "kron" or os.name == "nt" else "package default compilation",
            eager_kernel_mode=("unwrapped Kron kernels and eager probability scheduler"
                               if config.optimizer == "kron" and os.name == "nt" else None),
            reference=("https://github.com/roger-creus/stable-deep-rl-at-scale/tree/5018636839caaf94be46c52e1e7f0ae2916d480a"
                       if config.optimizer == "kron" else
                       REFERENCE_REPOSITORY)),
        sigreg=dict(enabled=config.sigreg_lambda > 0, coefficient=config.sigreg_lambda,
            num_slices=config.sigreg_num_slices, num_t=config.sigreg_num_t,
            t_max=config.sigreg_t_max, target="N(0, I)",
            representation=("shared second hidden pre-ReLU, after LayerNorm when enabled; one SIGReg term" if is_ppo
                            else "second hidden pre-ReLU, after LayerNorm when enabled; Q path unchanged"),
            sampling="each optimizer minibatch from latest on-policy rollout; resample directions each update",
            objective=("PPO loss" if is_ppo else "TD loss") + " + coefficient * (real characteristic-function MSE + imaginary MSE)",
            paper=SIGREG_PAPER, repository=SIGREG_REPOSITORY, commit=SIGREG_COMMIT),
        observation_order=["(b+180)/360", f"v/{env_config.observation_divisor:g}",
                           f"q/{env_config.observation_divisor:g}"],
        action_mapping={"0": "left", "1": "none", "2": "right"},
        physics_source="emulator/bird.swf enterFrame; old-angle death, wrapped b, unwrapped v",
        source_sha256=source_hashes,
        qualification="Model-only training and evaluation; not a true engine playthrough",
        tensorboard_log_dir=str((output/"tensorboard").resolve()),
        plasticity=dict(interval=config.plasticity_interval, requested_samples=config.hidden_size,
            sampling="latest rollout, uniform without replacement, independent RNG",
            measurement="after optimizer updates; first, every interval and final iteration",
            effective_rank="uncentered final hidden post-ReLU features, srank delta=0.01",
            dormant_tau=0., sign_entropy="pre-activation; binary >0 vs <=0, base 2",
            reduction="neuron-weighted across hidden layers; also per-layer",
            statistics_dtype="CPU float64 on model float32 activations",
            weight_norm="Frobenius per weight tensor and concatenated L2 total; includes output weights; excludes biases and normalization modules",
            sources=["https://arxiv.org/pdf/2502.01342", "https://arxiv.org/pdf/2010.14498",
                     "https://proceedings.mlr.press/v202/sokar23a/sokar23a.pdf",
                     "https://arxiv.org/pdf/2410.20634"]),
        wall_clock_start=datetime.now().astimezone().isoformat())
    metadata["game"] = env_config.game
    metadata['model_initialization']=transfer_provenance or dict(kind='fresh' if checkpoint is None else 'resume')
    if env_config.curriculum_objective:
        metadata['curriculum_reward']=dict(dense='100*delta clip(distance/100,0,1) -.01; clean+20; failure/timeout-5',
            final='100*finite_completion_reward_with_scale1_Phi',episode_fixed_mix=True,
            observation='289 = native288 plus episode mix',gate='last100 training >=40 clean; two successive stage greedy clean',
            ramp_physical_frames=5000000,hold_when_gate_fails=True,final_eval_mix=1.,
            qualifier='Progress stage favors partial progress; only fully final stage aligns undiscounted completion time')
    if env_config.qwop_reward_mode=='completion_distance':
        metadata['normalized_episode_objective']=dict(
            clean='clip((7500-finish_frame)/6000,0,1)',
            failure_or_timeout='-1+clip(final_torso_distance_m/100,0,1)',
            normalization='complete undiscounted episode return, not individual frame rewards or Q outputs',
            intermediate_reward='delta clip(torso_distance_m/100,0,1); no per-frame time cost',
            terminal_reward='target_return - previous accumulated return',
            timeout_bootstrap=False,posture_reward=False)
    initial_hash=hashlib.sha256()
    for key,value in agent.model.state_dict().items():
        initial_hash.update(key.encode('utf8'))
        initial_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
    metadata['initial_model_sha256']=initial_hash.hexdigest()
    if env_config.game == "qwop":
        from .qwop import source_metadata
        metadata.update(observation_order=["288-dimensional engine-state features; see RL/QWOP_MDP.md"],
            action_mapping={str(a): ''.join(k for b,k in enumerate('QWOP') if a & (1 << b)) or 'none' for a in range(16)},
            physics_source="downloaded QWOP Main.update and embedded Box2D; world.step(0.04,5,5)",
            engine_source_sha256=source_metadata(),
            qwop_backend=env_config.qwop_backend,
            qwop_workers=getattr(env, 'worker_count', 1),
            qwop_worker_mode=env_config.qwop_worker_mode,
            qwop_action_repeat=env_config.qwop_action_repeat,
            repeat_reward="sum gamma**i * original frame reward; episode_return remains undiscounted",
            discount_timebase="physical frames; gamma**duration and (gamma*lambda)**duration in PPO GAE",
            physics_runtime=(f"{env.engine_version}, binary batches; reconstructed desktop game update"
                             if env_config.qwop_backend == "chrome" else
                             f"embedded V8 {env.engine_version}, shared arrays; reconstructed desktop game update"
                             if env_config.qwop_backend == "embedded" else "Node/JSON reference Main.update"),
            qualification="Original float64 Box2D; render-free desktop rules retain camera bounds; Chrome matches original runtime; validation scope in QWOP_MDP.md",
            clear_definition="gameEnded and jumpLanded and not fallen; no distance-based replacement success",
            reward_definition=(dict(mode="completion_time",learning_gamma=config.gamma,
                undiscounted_return_matches_completion_time=True,
                discounted_objective_differs_from_undiscounted_return=config.gamma != 1.,
                horizon_frames=env_config.qwop_completion_horizon,
                time_cost_per_frame=1./env_config.qwop_completion_horizon,
                clean_landing_terminal_bonus=1.,
                failure_terminal_cost="-(horizon_frames - terminal_frame)/horizon_frames; includes timeout",
                base_episode_return="success: 1 - finish_frames/horizon_frames; any failure: -1",
                potential="scale * clip(torso_distance_m/100,0,1); zero at every terminal",
                potential_scale=env_config.qwop_potential_scale,
                shaped_episode_return="base_episode_return - potential(initial_state)",
                timeout_bootstrap=False) if env_config.completion_time_objective else
                dict(mode="progress",progress="signed difference of min(torso_distance, cap); uncapped if cap is null",
                progress_cap_m=env_config.qwop_progress_cap,time_penalty_per_frame=env_config.qwop_time_penalty,
                clean_landing_bonus=env_config.qwop_success_reward,failure_reward=env_config.death_reward)),
            observation_qualification="compact physical state plus joint caches; not a proven complete encoding of Box2D solver state")
    if env_config.qwop_reward_mode=='completion_distance':
        metadata['reward_definition']=dict(mode='completion_distance',learning_gamma=config.gamma,
            episode_return_range=[-1.,1.],success='clip((250-finish_seconds)/200,0,1)',
            failure_or_timeout='-1+clip(final_torso_distance_m/100,0,1)',
            intermediate_reward='delta Phi',time_cost_per_frame=0.,
            terminal_correction='failure: -1+initial Phi; clean: target-final Phi+initial Phi',
            reward_variant='dense_progress_no_time_cost',terminal_settlement=True,timeout_bootstrap=False,
            discounted_objective_differs_from_undiscounted_return=config.gamma!=1.,
            episode_return_range_basis='undiscounted sum; remaining Q values are not clipped')
    if env_config.qwop_reward_mode=='bounded_progress':
        metadata['reward_definition']=dict(mode='bounded_progress',learning_gamma=config.gamma,
            reward_variant='bounded_progress_time_native_landing',
            progress='delta clip(torso_distance_m-original_start_distance_m,0,150)',
            time_cost_per_frame=.01/170*env_config.qwop_bounded_learning_scale,
            clean_landing_terminal_bonus=20./170*env_config.qwop_bounded_learning_scale,
            failure_or_timeout_terminal_cost=5./170*env_config.qwop_bounded_learning_scale,
            normalizer=170.,horizon_frames=7500,
            learning_reward_scale=env_config.qwop_bounded_learning_scale,
            learning_reward_formula='learning_scale * (delta u-.01+20*clean-5*failure_or_timeout)/170',
            learning_episode_return_range=[-80./170*env_config.qwop_bounded_learning_scale,
                                          env_config.qwop_bounded_learning_scale],
            episode_logging_units='normalized performance return; not the learning reward sum when learning_scale!=1',
            episode_return_formula='(bounded_final_progress-.01*frames+20*clean-5*failure)/170',
            episode_return_range=[-80./170,1.],
            start_discounted_return_range=[-80./170*env_config.qwop_bounded_learning_scale,
                                          env_config.qwop_bounded_learning_scale],
            return_range_basis='original-start full episode; remaining Q outputs are not clipped',
            timeout_bootstrap=False,terminal_settlement=False,posture_reward=False,
            discounted_objective_differs_from_undiscounted_return=config.gamma!=1.,
            policy_invariance_claim=False)
    if env_config.qwop_reward_mode=='landing_dense':
        metadata['reward_definition']=dict(mode='landing_dense',learning_gamma=config.gamma,
            reward_variant='landing_dense_finish_zone',progress='u=clip(torso-original_start,0,150); z=u+20*clip((u-80)/30,0,1)',
            time_cost_per_frame=.01,clean_landing_terminal_bonus=20.,failure_or_timeout_terminal_cost=5.,
            normalizer=190.,learning_reward_scale=190.,horizon_frames=7500,
            learning_reward_formula='delta z-.01+20*clean-5*failure_or_timeout',
            episode_return_formula='(z_final-.01*frames+20*clean-5*failure)/190',
            episode_return_range=[-80./190,1.],learning_episode_return_range=[-80.,190.],
            start_discounted_return_range=[-80.,190.],finish_zone_start_m=80.,finish_zone_end_m=110.,finish_zone_credit=20.,
            episode_logging_units='normalized performance return; learning rewards use raw units',
            native_clean_progress_topup=False,terminal_time_refund=False,terminal_settlement=False,
            undiscounted_clean_strictly_outranks_failure=False,discounted_clean_failure_order_guaranteed=False,
            timeout_bootstrap=False,posture_reward=False,policy_invariance_claim=False)
    if env_config.qwop_reward_mode=='completion_priority':
        metadata['reward_definition']=dict(mode='completion_priority',learning_gamma=config.gamma,
            reward_variant='completion_priority_dense_raw',
            progress='delta clip(torso_distance_m-original_start_distance_m,0,100); native clean terminal progress=100',
            time_cost_per_frame=.02,clean_landing_terminal_bonus=100.,failure_or_timeout_terminal_cost=50.,
            normalizer=200.,learning_reward_scale=200.,horizon_frames=7500,
            learning_reward_formula='delta achieved_progress-.02+100*clean-50*failure_or_timeout',
            episode_return_formula='clean: (200-.02*frames)/200; failure: (bounded_progress-.02*frames-50)/200',
            episode_return_range=[-1.,1.],learning_episode_return_range=[-200.,200.],
            start_discounted_return_range=[-200.,200.],
            clean_reported_return_range=[.25,1.],failure_reported_return_upper_bound=.25,
            episode_logging_units='normalized performance return; learning rewards use raw units',
            native_clean_progress_topup=True,terminal_time_refund=False,
            undiscounted_clean_strictly_outranks_failure=True,
            discounted_clean_failure_order_guaranteed=False,
            timeout_bootstrap=False,terminal_settlement=True,
            terminal_settlement_kind='native clean progress topup to100 only; no time refund',
            posture_reward=False,
            policy_invariance_claim=False)
    if env_config.game == "struggling":
        from .struggling import DATA
        metadata.update(observation_order=["167-dimensional full internal-state encoding: pose, callbacks, button/click, six blocks, entire queued pattern"],
            action_mapping={"0": "released", "1": "pressed (events only on button edges)"},
            physics_source="emulator/struggling.swf SetGame + MapData; measured stage/character/rope order",
            swf_sha256=DATA["artifact_sha256"],
            clear_definition="goFinish entry; terminal alive reward, no separate clear bonus",
            progress_metric="blocks created; TensorBoard evaluation reports clear_rate and q=level+1",
            randomness="independent MapData pattern draws; evaluation uses fixed independent seed 10001")
    if checkpoint is not None:
        new_source_hashes = metadata["source_sha256"]
        metadata = json.loads((output/"config.json").read_text(encoding="utf-8"))
        metadata.setdefault("resume_history", []).append(dict(
            checkpoint=str(Path(resume).resolve()), global_step=checkpoint["global_step"],
            resumed_at=datetime.now().astimezone().isoformat(), source_sha256=new_source_hashes,
            scope="Model and optimizer restored; environment episodes and RNG restarted because legacy checkpoint did not store simulator/RNG state"))
    metadata["logging"] = dict(format="tensorboard", schema_version=3, baseline_episodes=baseline_episodes,
        episode_logging="one episode_return and score per termination/truncation, at the ending global_step; no episode averaging",
        training_tags=training_tags(env_config.game, config.algorithm, config.sigreg_lambda > 0),
        evaluation_tags=evaluation_tags(env_config.game))
    metadata["score"] = (dict(definition="original QWOP score, Math.round(world center or landing contact x)/10", units="meters")
        if env_config.game == "qwop" else
        dict(definition="original displayed distance_m", units="meters")
        if env_config.game == "walk-the-stork" else
        dict(definition="original displayed coin points and completed gold-group bonuses",
            sources="SetGame.addPoint, AddNum.Add, CoinItem, ItemData, SecurityNumber increment limit 200",
            coin_rng="independent stream; does not advance terrain or policy RNG",
            observation_and_reward="unchanged; coins and score tracked only for reporting"))
    startup_summary = format_training_summary(agent, env_config, metadata)
    summary_name = f"startup_summary.resume_{checkpoint['global_step']}.txt" if checkpoint else "startup_summary.txt"
    (output/summary_name).write_text(startup_summary, encoding="utf-8")
    print(startup_summary, flush=True)
    print_optimizer_notice(config)
    stored_baseline = metadata.get("random_baseline")
    if stored_baseline and stored_baseline.get("evaluation_episodes") == baseline_episodes:
        baseline = stored_baseline
    else:
        baseline = evaluate_random_baseline(env_config, baseline_episodes)
    metadata["random_baseline"] = baseline
    write_json(output/"config.json", metadata)
    curriculum=None
    if env_config.curriculum_objective:
        from .qwop_curriculum import CurriculumController
        curriculum=CurriculumController()
        (output/'run_support').mkdir(parents=True,exist_ok=True)
        env.set_mix(0.)
    next_obs = env.reset()
    episodes = 0
    observed_clean_episodes = 0 if previous_status is None else previous_status.get('observed_clean_episodes')
    global_step = checkpoint['global_step'] if checkpoint else 0
    decision_steps = start_iteration*config.batch_size
    physical_frames = previous_status.get('physical_frames',global_step) if previous_status else 0
    best_eval = None
    best_frames = -1
    max_training_q = 1.
    v_min_so_far = v_max_so_far = 1.
    training_seconds = evaluation_seconds = 0.
    recent_clears = []
    elapsed_offset = 0.
    if previous_status is not None:
        episodes = previous_status["episodes"]
        best_eval = previous_status["best_eval"]
        best_frames = best_eval["safe_frames"] if best_eval else -1
        max_training_q = previous_status["max_training_q"]
        v_min_so_far, v_max_so_far = previous_status["v_min_so_far"], previous_status["v_max_so_far"]
        training_seconds, evaluation_seconds = previous_status["training_seconds"], previous_status["evaluation_seconds"]
        elapsed_offset = previous_status["elapsed_seconds"]
        recent_clears = previous_status.get("recent_clears", [])[-50:]
        metrics = checkpoint["eval"]
    started = time.perf_counter()
    last_status_write = started
    status = dict(state="running", algorithm=config.algorithm, run_kind=run_kind, total_timesteps=effective_total,
                  total_iterations=nominal_iterations, global_step=global_step, iteration=start_iteration,
                  timestep_unit=timestep_unit,physical_frames=physical_frames,decision_steps=decision_steps,
                  output=str(output), best_eval=best_eval)
    write_json(output/"status.json", status)
    train_tags = training_tags(env_config.game, config.algorithm, config.sigreg_lambda > 0)
    eval_tags = evaluation_tags(env_config.game)
    with tqdm(total=effective_total, initial=global_step, desc=label, unit="step", unit_scale=True,
              dynamic_ncols=True, ascii=True, mininterval=1.0,
              disable=not sys.stderr.isatty()) as progress, \
         SummaryWriter(log_dir=str(output/"tensorboard"), max_queue=100, flush_secs=10) as writer:
        writer.add_text("run/config", "```json\n" + json.dumps(metadata, indent=2) + "\n```", global_step)
        writer.add_text("run/summary", "```text\n" + startup_summary + "\n```", global_step)
        writer.add_scalar("baseline_random_episode_return", baseline["ep_return"], 0)

        def recovery_state():
            return dict(status, global_step=global_step, iteration=(completed_iterations if complete_episodes else decision_steps//config.batch_size),
                physical_frames=physical_frames,decision_steps=decision_steps,
                episodes=episodes, observed_clean_episodes=observed_clean_episodes,
                best_eval=best_eval, max_training_q=max_training_q,
                v_min_so_far=v_min_so_far, v_max_so_far=v_max_so_far,
                training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
                elapsed_seconds=elapsed_offset+time.perf_counter()-started,
                recent_clears=recent_clears[-50:], random_baseline=baseline)

        completed_iterations=start_iteration
        try:
            if transfer_provenance is not None:
                metrics=evaluate(agent.model,env_config)
                write_json(output/'initial_evaluation.json',metrics)
                from .qwop import is_better_qwop_evaluation
                if is_better_qwop_evaluation(metrics,None):
                    best_eval=dict(iteration=0,global_step=0,**metrics)
                    best_frames=metrics['safe_frames']
                    save_checkpoint(output/'best.pt',agent,config,env_config,0,0,metrics,recovery_state())
                log_scalars(writer,dict(iteration=0,global_step=0,**metrics),eval_tags,0)
            next_eval_frame = ((global_step//evaluation_frame_interval+1)*evaluation_frame_interval
                               if evaluation_frame_interval else None)
            next_plasticity_frame = ((global_step//plasticity_frame_interval+1)*plasticity_frame_interval
                                     if plasticity_frame_interval else None)
            completed_iterations = start_iteration
            for iteration in range(start_iteration, iterations):
                if global_step >= effective_total:
                    break
                iteration_global_start = global_step
                iteration_start = time.perf_counter()
                if config.anneal_lr:
                    agent.set_learning_rate(config.learning_rate*(1-iteration/iterations))
                completed_batches = []
                rollout_max_q = torch.tensor(max_training_q, device=device,
                                             dtype=env.dtype)
                rollout_v_min = (torch.tensor(float('inf'), dtype=env.dtype, device=device)
                                 if env_config.game == "qwop" else env.state[:, 1].min())
                rollout_v_max = (torch.tensor(float('-inf'), dtype=env.dtype, device=device)
                                 if env_config.game == "qwop" else env.state[:, 1].max())
                if complete_episodes:
                    from .ppo_complete_episodes import collect_complete_episodes
                    complete_batch=collect_complete_episodes(agent,env,env_config)
                    next_obs=complete_batch.next_obs
                    rollout_max_q=torch.tensor(max(max_training_q,complete_batch.max_q),device=device,dtype=env.dtype)
                    rollout_v_min=torch.tensor(complete_batch.velocity_min,device=device,dtype=env.dtype)
                    rollout_v_max=torch.tensor(complete_batch.velocity_max,device=device,dtype=env.dtype)
                    epsilon=None
                for step in range(0 if complete_episodes else config.num_steps):
                    if not frame_budget:
                        global_step += config.num_envs
                    if is_ppo:
                        epsilon = None
                        actions = agent.act(step, next_obs)
                    else:
                        epsilon = linear_schedule(config.start_epsilon, config.final_epsilon,
                            config.exploration_fraction*effective_total, global_step)
                        actions = agent.act(step, next_obs, epsilon)
                    outcome = env.step(actions)
                    learning_terminal = env_config.learning_terminated(outcome.terminated,outcome.truncated)
                    if is_ppo and outcome.transition_frames is not None:
                        agent.record_outcomes(step,outcome.rewards,learning_terminal,
                            outcome.truncated,outcome.final_obs,outcome.transition_frames)
                    else:
                        agent.record_outcomes(step, outcome.rewards, learning_terminal,
                                              outcome.truncated, outcome.final_obs)
                    next_obs = outcome.obs
                    rollout_max_q = torch.maximum(rollout_max_q, outcome.episode_q.max())
                    rollout_v_min = torch.minimum(rollout_v_min, outcome.velocity.min())
                    rollout_v_max = torch.maximum(rollout_v_max, outcome.velocity.max())
                    done = outcome.terminated | outcome.truncated
                    # Keep episode accounting on device throughout the rollout.
                    # Filtering on CPU after one transfer avoids a CUDA sync per frame.
                    success = outcome.episode_success if env_config.game in ("struggling", "qwop") else torch.zeros_like(done)
                    completed_batches.append(torch.stack((done.to(env.dtype), success.to(env.dtype),
                        outcome.episode_returns.to(env.dtype), outcome.episode_score.to(env.dtype),
                        (outcome.transition_frames.to(env.dtype) if outcome.transition_frames is not None
                         else torch.ones_like(done,dtype=env.dtype))), dim=1))
                episode_batch = complete_batch.episode_batch if complete_episodes else torch.stack(completed_batches).cpu().numpy()
                rollout_physical_frames = int(episode_batch[...,4].sum())
                physical_frames += rollout_physical_frames
                decision_steps += rollout_physical_frames if complete_episodes else config.batch_size
                if frame_budget:
                    global_step += rollout_physical_frames
                finished_run = global_step >= effective_total
                completed_iterations = iteration+1
                loss, mean_prediction = agent.learn(agent.compute_returns(next_obs))
                plasticity_metrics = {}
                plasticity_due = (global_step >= next_plasticity_frame if next_plasticity_frame else
                                  (iteration+1)%config.plasticity_interval==0)
                if iteration == 0 or plasticity_due or finished_run:
                    plasticity_observations=agent.obs_buf
                    if complete_episodes:
                        from .ppo_complete_episodes import sample_valid_observations
                        plasticity_observations=sample_valid_observations(agent,plasticity_rng,config.hidden_size)
                    plasticity_metrics = measure_plasticity(agent.model, plasticity_observations, plasticity_rng)
                    plasticity_metrics["plasticity_global_step"] = global_step
                    if next_plasticity_frame:
                        next_plasticity_frame=(global_step//plasticity_frame_interval+1)*plasticity_frame_interval
                max_training_q, v_min, v_max = torch.stack(
                    (rollout_max_q, rollout_v_min, rollout_v_max)).cpu().tolist()
                v_min_so_far = min(v_min_so_far, v_min)
                v_max_so_far = max(v_max_so_far, v_max)
                frame_offsets = np.cumsum(episode_batch[...,4].sum(axis=1))
                for step, batch in enumerate(episode_batch):
                    finished = batch[batch[:, 0].astype(bool)]
                    ended_step = (iteration_global_start+int(frame_offsets[step]) if frame_budget else
                                  global_step-config.batch_size+(step+1)*config.num_envs)
                    for _, _, episode_return, score, _ in finished:
                        writer.add_scalar("train/episode_return", float(episode_return), ended_step)
                        writer.add_scalar("train/score", float(score), ended_step)
                if env_config.game in ("struggling", "qwop"):
                    clears = episode_batch[..., 1][episode_batch[..., 0].astype(bool)]
                    episodes += len(clears)
                    if observed_clean_episodes is not None:
                        observed_clean_episodes += int(clears.astype(bool).sum())
                    recent_clears = (recent_clears + clears.astype(bool).tolist())[-50:]
                    if curriculum is not None:
                        curriculum.observe(clears)
                        env.set_mix(curriculum.advance(rollout_physical_frames))
                else:
                    episodes += int(episode_batch[..., 0].sum())
                training_seconds += time.perf_counter()-iteration_start
                eval_due = (global_step >= next_eval_frame if next_eval_frame else
                            (iteration+1)%config.eval_interval==0)
                if eval_due or finished_run:
                    progress.set_description(f"{label} eval", refresh=True)
                    evaluation_start = time.perf_counter()
                    metrics = evaluate(agent.model, env_config)
                    if curriculum is not None:
                        stage=evaluate(agent.model,replace(env_config,qwop_curriculum_eval_mix=curriculum.mix))
                        curriculum.evaluate(stage['clear_rate']==1.)
                        for key in ('score','clear_rate','finish_time_seconds','time_100m_seconds'):
                            if stage.get(key) is not None:
                                writer.add_scalar('curriculum/stage_'+key,stage[key],global_step)
                        with (output/'run_support/curriculum_events.jsonl').open('a',encoding='utf8') as f:
                            f.write(json.dumps(dict(global_step=global_step,stage_eval=stage,
                                final_objective_eval=metrics,**curriculum.snapshot()))+'\n')
                        if stage['clear_rate']==1.:
                            save_checkpoint(output/'stage_latest_clean.pt',agent,config,
                                replace(env_config,qwop_curriculum_eval_mix=curriculum.mix),
                                global_step,iteration+1,stage,recovery_state())
                    is_best = metrics["safe_frames"] > best_frames
                    if env_config.game == "struggling" and best_eval is not None:
                        is_best = (metrics["clear_rate"], metrics["mean_blocks"]) > (
                            best_eval["clear_rate"], best_eval["mean_blocks"])
                    if env_config.game == "qwop":
                        from .qwop import is_better_qwop_evaluation
                        is_best = is_better_qwop_evaluation(metrics, best_eval)
                    if is_best:
                        best_frames = metrics["safe_frames"]
                        best_eval = dict(iteration=iteration+1, global_step=global_step, **metrics)
                        save_checkpoint(output/"best.pt", agent, config, env_config,
                                        global_step, iteration+1, metrics, recovery_state())
                    save_checkpoint(output/"latest.pt", agent, config, env_config,
                                    global_step, iteration+1, metrics, recovery_state())
                    log_scalars(writer, dict(metrics, iteration=iteration+1, global_step=global_step), eval_tags, global_step)
                    evaluation_seconds += time.perf_counter()-evaluation_start
                    if next_eval_frame:
                        next_eval_frame=(global_step//evaluation_frame_interval+1)*evaluation_frame_interval
                    progress.set_description(label, refresh=False)
                elapsed = elapsed_offset + time.perf_counter()-started
                row = dict(iteration=iteration+1, global_step=global_step, episodes=episodes,
                    observed_clean_episodes=observed_clean_episodes,
                    physical_frames=physical_frames,decision_steps=decision_steps,
                    epsilon=epsilon, learning_rate=agent.optimizer.param_groups[0]["lr"],
                    weight_decay=agent.optimizer.param_groups[0]["weight_decay"],
                    loss=loss, **({"mean_value": mean_prediction} if is_ppo else {"mean_q": mean_prediction}),
                    max_training_q=max_training_q, elapsed_seconds=elapsed,
                    v_min=v_min, v_max=v_max, v_abs_max=max(abs(v_min), abs(v_max)),
                    v_min_so_far=v_min_so_far, v_max_so_far=v_max_so_far,
                    v_abs_max_so_far=max(abs(v_min_so_far), abs(v_max_so_far)),
                    training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
                    timesteps_per_second=global_step/max(elapsed, 1e-9))
                row.update(plasticity_metrics)
                row.update(agent.last_learning_metrics)
                if curriculum is not None:
                    row['curriculum']=curriculum.snapshot()
                    row['curriculum_episode_mix_min']=float(env.mix.min())
                    row['curriculum_episode_mix_max']=float(env.mix.max())
                    writer.add_scalar('curriculum/mix',curriculum.mix,global_step)
                    writer.add_scalar('curriculum/recent_100_clean_count',sum(curriculum.clears),global_step)
                row["recent_clear_rate"] = float(np.mean(recent_clears)) if recent_clears else None
                log_scalars(writer, prepare_training_row(row, config.algorithm), train_tags, global_step)
                postfix = dict(loss=f"{loss:.2g}",
                    eval=metrics["safe_frames"] if best_eval is not None else "-",
                    best=best_frames if best_eval is not None else "-")
                postfix.update({"ent": f"{row.get('policy_entropy', 0):.2f}"} if is_ppo
                               else {"eps": f"{epsilon:.2f}"})
                progress.set_postfix(postfix, refresh=False)
                progress.update(rollout_physical_frames if frame_budget else config.batch_size)
                status.update(row, best_eval=best_eval,
                    remaining_seconds_estimate=max(0,effective_total-global_step)
                        /max(row["timesteps_per_second"], 1e-9))
                if frame_budget:
                    status['total_iterations']=math.ceil(effective_total/max(global_step/(iteration+1),1))
                status["recent_clears"] = recent_clears[-50:]
                # Publish progress for external completion/crash watchers.
                if time.perf_counter() - last_status_write >= 10:
                    write_json(output/"status.json", status)
                    last_status_write = time.perf_counter()
            save_checkpoint(output/"final.pt", agent, config, env_config,
                            global_step, completed_iterations, metrics, recovery_state())
            status.update(state="completed", best_eval=best_eval, final_eval=metrics,
                total_iterations=completed_iterations,
                elapsed_seconds=elapsed_offset + time.perf_counter()-started,
                remaining_seconds_estimate=0., completed_at=datetime.now().astimezone().isoformat())
            write_json(output/"status.json", status)
            write_json(output/"results.json", dict(metadata=metadata, **status,
                                                   random_baseline=baseline))
        except BaseException as error:
            save_checkpoint(output/"interrupted.pt", agent, config, env_config,
                            global_step, status["iteration"], best_eval, recovery_state())
            status.update(state="interrupted" if isinstance(error, KeyboardInterrupt)
                          else "failed", error=repr(error))
            write_json(output/"status.json", status)
            raise
        finally:
            if hasattr(env, "close"):
                env.close()
    return status


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--algorithm", choices=("pqn", "ppo"), default="pqn")
    selected, _ = selection.parse_known_args()
    defaults = PPOConfig() if selected.algorithm == "ppo" else PQNConfig()
    parser = argparse.ArgumentParser(parents=[selection])
    parser.add_argument("--total-timesteps", type=int, required=True)
    parser.add_argument("--game", choices=("walk-the-stork", "struggling", "qwop"), default="walk-the-stork")
    parser.add_argument("--qwop-backend", choices=("chrome", "embedded", "node"), default=None,
                        help="Chrome V8/binary batches (default); legacy MiniRacer or Node reference")
    parser.add_argument("--qwop-workers", type=int, default=None,
                        help="Chrome physics worker shards; env-config default (QWOP: 6), 1 selects serial physics")
    parser.add_argument("--qwop-worker-mode", choices=("thread", "process"), default=None,
                        help="Web Worker threads or independent Chrome processes with shared-memory batches")
    parser.add_argument('--qwop-action-repeat',type=int,choices=(1,2),default=None,
                        help='QWOP PPO: hold action for this many physical frames, stopping on termination')
    parser.add_argument('--timestep-unit',choices=('decisions','frames'),default='decisions',
                        help='Budget/logging axis; frames currently supports QWOP PPO')
    parser.add_argument('--evaluation-frame-interval',type=int,default=None)
    parser.add_argument('--plasticity-frame-interval',type=int,default=None)
    parser.add_argument("--resume", type=Path, help="Continue model/optimizer in the same output folder; legacy environment/RNG states restart")
    parser.add_argument("--output", type=Path,
        help="Run directory; default RL/results/{game}/{algorithm}_{timestamp}. Legacy paths directly under RL/results are grouped by game.")
    parser.add_argument("--baseline-episodes", type=int, default=100, help="Random-policy episodes averaged before training (default: 100)")
    parser.add_argument("--run-kind", choices=("calibration", "training"), default="training")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--optimizer", choices=("adam", "adamw", "kron"), default=defaults.optimizer,
                        help="Optimizer (default: %(default)s)")
    parser.add_argument("--weight-decay", "--weight_decay", type=float,
                        default=defaults.weight_decay,
                        help="Optimizer weight decay; 0 disables decay (default: %(default)s)")
    parser.add_argument("--sigreg-lambda", "--sigreg_lambda", type=float,
                        default=defaults.sigreg_lambda,
                        help="SIGReg coefficient; 0 disables regularization (default: %(default)s)")
    parser.add_argument("--sigreg-num-slices", "--sigreg_num_slices", type=int,
                        default=defaults.sigreg_num_slices,
                        help="Random unit projections per SIGReg update (default: %(default)s)")
    parser.add_argument("--sigreg-num-t", "--sigreg_num_t", type=int,
                        default=defaults.sigreg_num_t,
                        help="Frequency grid points for SIGReg (default: %(default)s)")
    parser.add_argument("--sigreg-t-max", "--sigreg_t_max", type=float,
                        default=defaults.sigreg_t_max,
                        help="SIGReg frequency grid spans [-t_max, t_max] (default: %(default)s)")
    parser.add_argument("--learning-rate", "--learning_rate", type=float,
                        default=defaults.learning_rate,
                        help="Actual optimizer learning rate; no automatic Kron scaling (default: %(default)s)")
    parser.add_argument("--start-epsilon", "--start_epsilon", type=float,
                        default=getattr(defaults, "start_epsilon", None),
                        help="Initial random-action probability (default: %(default)s)")
    parser.add_argument("--final-epsilon", "--final_epsilon", type=float,
                        default=getattr(defaults, "final_epsilon", None),
                        help="Final random-action probability (default: %(default)s)")
    parser.add_argument("--exploration-fraction", "--exploration_fraction", type=float,
                        default=getattr(defaults, "exploration_fraction", None),
                        help="Fraction of total steps used for epsilon decay (default: %(default)s)")
    parser.add_argument("--env-config", type=Path, default=ROOT/"approved_env.json")
    parser.add_argument("--plasticity-interval", "--plasticity_interval", type=int,
                        default=defaults.plasticity_interval,
                        help="Rollout iterations between plasticity measurements (default: %(default)s)")
    for name in ("num_envs", "num_steps", "num_minibatches", "update_epochs", "hidden_size", "eval_interval"):
        parser.add_argument("--" + name.replace("_", "-"), "--" + name, type=int,
                            default=getattr(defaults, name), help="Default: %(default)s")
    for name in ("gamma", "max_grad_norm"):
        parser.add_argument("--" + name.replace("_", "-"), type=float,
                            default=getattr(defaults, name), help="Default: %(default)s")
    for name in ("anneal_lr", "layer_norm"):
        parser.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction,
                            default=getattr(defaults, name), help="Default: %(default)s")
    parser.add_argument('--qwop-completion-q-bounds',action='store_true',
                        help='PQN only: finite gamma1 completion return bounds, scale1')
    parser.add_argument('--qwop-curriculum-q-bounds',action='store_true',
                        help='PQN only: episode-context reward curriculum with bounded Q')
    for name in ("gae_lambda", "clip_coef", "ent_coef", "vf_coef", "target_kl"):
        parser.add_argument("--" + name.replace("_", "-"), type=float,
                            default=getattr(defaults, name, None), help="PPO only; default: %(default)s")
    for name in ("norm_adv", "clip_vloss"):
        parser.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction,
                            default=getattr(defaults, name, None), help="PPO only; default: %(default)s")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    common = dict(seed=args.seed,
                     optimizer=args.optimizer, learning_rate=args.learning_rate,
                     weight_decay=args.weight_decay,
                     sigreg_lambda=args.sigreg_lambda,
                     sigreg_num_slices=args.sigreg_num_slices,
                     sigreg_num_t=args.sigreg_num_t, sigreg_t_max=args.sigreg_t_max,
                     plasticity_interval=args.plasticity_interval)
    for name in ("num_envs", "num_steps", "num_minibatches", "update_epochs", "hidden_size",
                 "eval_interval", "gamma", "max_grad_norm", "anneal_lr", "layer_norm"):
        common[name] = getattr(args, name)
    if selected.algorithm == "ppo":
        if args.qwop_completion_q_bounds or args.qwop_curriculum_q_bounds:
            parser.error('Finite Q bounds are PQN only')
        if any(getattr(args, name) is not None for name in ("start_epsilon", "final_epsilon", "exploration_fraction")):
            parser.error("PPO samples actions from its policy and does not use epsilon options")
        for name in ("gae_lambda", "clip_coef", "ent_coef", "vf_coef", "target_kl", "norm_adv", "clip_vloss"):
            common[name] = getattr(args, name)
    else:
        if any(getattr(args, name) is not None for name in ("gae_lambda", "clip_coef", "ent_coef", "vf_coef", "target_kl", "norm_adv", "clip_vloss")):
            parser.error("PPO-specific options require --algorithm ppo")
        common.update(start_epsilon=args.start_epsilon, final_epsilon=args.final_epsilon,
                      exploration_fraction=args.exploration_fraction,
                      qwop_completion_q_bounds=args.qwop_completion_q_bounds,
                      qwop_curriculum_q_bounds=args.qwop_curriculum_q_bounds)
    config = replace(defaults, **common)
    if args.qwop_completion_q_bounds or args.qwop_curriculum_q_bounds:
        if args.game!='qwop':parser.error('QWOP Q bounds require --game qwop')
        config=replace(config,observation_dim=289 if args.qwop_curriculum_q_bounds else 288,action_dim=16)
    try:
        config.validate()
    except ValueError as error:
        parser.error(str(error))
    if args.game == "qwop" and args.env_config == ROOT/"approved_env.json":
        args.env_config = ROOT/"qwop_env.json"
    env_config = EnvConfig(**json.loads(args.env_config.read_text(encoding="utf-8")))
    env_config = replace(env_config, game=args.game)
    if args.game == 'qwop':
        env_config = replace(env_config, qwop_backend=args.qwop_backend or 'chrome')
        if args.qwop_workers is not None:
            env_config = replace(env_config, qwop_workers=args.qwop_workers)
        elif env_config.qwop_backend != 'chrome':
            env_config = replace(env_config, qwop_workers=1)
        if args.qwop_worker_mode is not None:
            env_config = replace(env_config, qwop_worker_mode=args.qwop_worker_mode)
        elif env_config.qwop_backend != 'chrome':
            env_config = replace(env_config, qwop_worker_mode='thread')
        if args.qwop_action_repeat is not None:
            env_config=replace(env_config,qwop_action_repeat=args.qwop_action_repeat)
    elif any(v is not None for v in (args.qwop_backend,args.qwop_workers,args.qwop_worker_mode,args.qwop_action_repeat)):
        parser.error('QWOP runtime options are only valid for QWOP')
    try:
        env_config.validate()
        env_config.validate_training_objective(config)
    except ValueError as error:
        parser.error(str(error))
    if args.game == "struggling" and args.env_config == ROOT/"approved_env.json":
        env_config = replace(env_config, eval_episodes=16)
    kwargs = dict(baseline_episodes=args.baseline_episodes)
    if args.timestep_unit!='decisions':
        kwargs['timestep_unit']=args.timestep_unit
    for name in ('evaluation_frame_interval','plasticity_frame_interval'):
        if getattr(args,name) is not None:
            kwargs[name]=getattr(args,name)
    if args.resume is not None:
        kwargs["resume"] = args.resume
    output = resolve_output(args.output, args.game, selected.algorithm, args.resume)
    print(f"Run directory: {output.resolve()}", flush=True)
    result = train(config, env_config, args.total_timesteps, output,
                   args.run_kind, device, **kwargs)
    best = result['best_eval']
    best_label = ("no qualifying evaluation" if best is None else
                  f"{best['finish_time_seconds']:.3f}s clean finish" if env_config.game == "qwop" else
                  f"{best['safe_frames']:,} safe frames")
    print(f"Completed | steps={result['global_step']:,} | "
          f"elapsed={result['elapsed_seconds']/60:.1f} min | "
          f"best={best_label} | "
          f"final={result['final_eval']['safe_frames']:,} safe frames", flush=True)


if __name__ == "__main__":
    main()
