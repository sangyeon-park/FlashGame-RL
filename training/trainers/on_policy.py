"""Train PQN or CleanRL-style PPO using common batched physics/logging."""

from runtime.paths import PROJECT_ROOT, resource_path
from training.evaluation import evaluate, evaluate_random_baseline
from training.checkpoints import save_checkpoint, write_json
from training.fast_checkpoint import save_fast_checkpoint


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

from algorithms.pqn import PQNAgent, linear_schedule
from configs.schema import EnvConfig, PQNConfig, PPOConfig, REFERENCE_COMMIT, REFERENCE_REPOSITORY, CLEANRL_COMMIT, CLEANRL_REPOSITORY
from algorithms.ppo import PPOAgent
from envs.walk_the_stork.env import VectorStorkEnv, observations
from games.walk_the_stork.simulator.physics import transition
from training.metrics import measure_plasticity
from training.optimizers import print_optimizer_notice
from training.regularization import SIGREG_COMMIT, SIGREG_PAPER, SIGREG_REPOSITORY
from training.logging import evaluation_tags, training_tags, prepare_training_row, log_scalars
from training.summary import format_training_summary
from training.progress import TrainingProgress

ROOT = PROJECT_ROOT


def resolve_output(output, game, algorithm, resume=None):
    """Group managed runs by game; retain explicitly supplied external paths."""
    if output is None:
        if resume is not None:
            return Path(resume).parent
        return resource_path('RL/results') / game / f"{algorithm}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output = Path(output)
    if output.resolve().parent == (resource_path('RL/results')).resolve():
        name = output.name.removeprefix(f"{game}_")
        return output.parent / game / name
    return output




def set_seed(seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)








def train(config, env_config, total_timesteps, output, run_kind, device, resume=None, baseline_episodes=100,
          timestep_unit='decisions', evaluation_frame_interval=None, plasticity_frame_interval=None,
          prepared_output=False, model_initialization=None, progress_interval=10., show_progress=True):
    # Startup/baseline errors used to occur outside the rollout loop's finally,
    # retaining the environment and its browsers until interpreter exit.
    with ExitStack() as cleanup:
        return _train(config,env_config,total_timesteps,output,run_kind,device,
            resume=resume,baseline_episodes=baseline_episodes,timestep_unit=timestep_unit,
            evaluation_frame_interval=evaluation_frame_interval,
            plasticity_frame_interval=plasticity_frame_interval,prepared_output=prepared_output,
            model_initialization=model_initialization,
            progress_interval=progress_interval,show_progress=show_progress,
            _cleanup=cleanup)


def _train(config, env_config, total_timesteps, output, run_kind, device, resume=None, baseline_episodes=100,
          timestep_unit='decisions', evaluation_frame_interval=None, plasticity_frame_interval=None,
          prepared_output=False, _cleanup=None, model_initialization=None, progress_interval=10., show_progress=True):
    from torch.utils.tensorboard import SummaryWriter

    config.validate()
    reporter = TrainingProgress(output, progress_interval, enabled=show_progress)
    env_config.validate()
    env_config.validate_training_objective(config)
    if model_initialization is not None:
        if resume is not None or config.algorithm!='ppo' or not env_config.completion_time_objective:
            raise ValueError('Completed-policy transfer requires a new completion-time PPO run without resume')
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
    if resume is not None and env_config.game == 'qwop' and env_config.qwop_observation_features is None:
        from training.checkpoints import checkpoint_env_config
        saved_inputs = checkpoint_env_config(torch.load(resume, map_location='cpu', weights_only=False))
        env_config = replace(env_config, qwop_observation_features=saved_inputs.qwop_observation_features)
    from envs.registry import game_definition
    observation_dim, action_dim = game_definition(env_config.game).dimensions(env_config)
    config = replace(config, observation_dim=observation_dim, action_dim=action_dim)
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
        from training.checkpoints import checkpoint_env_config
        saved_env = checkpoint_env_config(checkpoint).to_dict()
        saved_config={key: value for key, value in checkpoint['config'].items() if key in config.to_dict()}
        saved_config.setdefault('model','mlp')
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
        if previous_status.get("resumable") is False:
            raise ValueError("Checkpoint was saved during an optimizer update; resume from latest.pt instead")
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
    from algorithms.registry import make_algorithm
    agent = make_algorithm(config, device, game=env_config.game)
    transfer_provenance=None
    if model_initialization is not None:
        from experiments.qwop.html.transfer import initialize_model
        transfer_provenance=initialize_model(agent,model_initialization)
    if checkpoint is not None:
        agent.model.load_state_dict(checkpoint["model_state_dict"])
        agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    plasticity_rng = np.random.default_rng(torch.initial_seed() ^ 0x504C4153544943)
    # Finish and close baseline worlds before constructing the persistent
    # training batch. QWOP's 100-world baseline otherwise doubles worker pools.
    stored_baseline = (json.loads((output/"config.json").read_text(encoding="utf-8"))
                       .get("random_baseline") if checkpoint is not None else None)
    if stored_baseline and stored_baseline.get("evaluation_episodes") == baseline_episodes:
        baseline = stored_baseline
    else:
        if show_progress:
            print(f"[Startup] Random baseline: {baseline_episodes} episodes; training environments follow after it closes.", flush=True)
        baseline = evaluate_random_baseline(env_config, baseline_episodes)
    if show_progress:
        print(f"[Startup] Creating {config.num_envs} training environments on {device}.", flush=True)
    from envs.registry import make_tensor_env
    env = make_tensor_env(env_config.game,config.num_envs,device,config=env_config)
    if _cleanup is not None and hasattr(env,'close'):
        _cleanup.callback(env.close)
    from runtime.snapshot import source_hashes as capture_source_hashes
    source_hashes = capture_source_hashes()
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
        architecture_initialization=("PyTorch defaults; finite Q bounds with final bias -4"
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
    from importlib import import_module
    from envs.registry import task_package
    package=task_package(env_config.game)
    state_definition=import_module(package+'.state')
    metadata['observation_order']=(list(state_definition.FEATURES) if env_config.game=='walk-the-stork' else
        list(state_definition.feature_names(env_config.qwop_observation_features)) if env_config.game=='qwop' else list(state_definition.feature_names()))
    metadata['task_editing_files']={'state':package.replace('.','/')+'/state.py',
                                    'reward':package.replace('.','/')+'/reward.py'}
    metadata["game"] = env_config.game
    metadata['model_initialization']=transfer_provenance or dict(kind='fresh' if checkpoint is None else 'resume')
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
        from envs.qwop.html.env import source_metadata
        metadata.update(observation_definition='envs/qwop/html/state.py; docs/mdp/qwop.md',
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
    if env_config.humanoid_reward:
        metadata['reward_definition']=env_config.qwop_run_reward_definition
        metadata['task_editing_files']['reward']='envs/qwop/html/reward.js'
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
        from envs.struggling.env import DATA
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
    metadata["random_baseline"] = baseline
    write_json(output/"config.json", metadata)
    next_obs = env.reset()
    episodes = 0
    observed_clean_episodes = 0 if previous_status is None else previous_status.get('observed_clean_episodes')
    global_step = checkpoint['global_step'] if checkpoint else 0
    decision_steps = start_iteration*config.batch_size
    physical_frames = previous_status.get('physical_frames',global_step) if previous_status else 0
    best_eval = None
    fast_metadata = output / 'best_fast.json'
    best_fast_eval = (json.loads(fast_metadata.read_text(encoding='utf8'))['eval']
                      if fast_metadata.exists() else None)
    latest_eval = None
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
        latest_eval = previous_status.get('latest_eval')
        if latest_eval is None and metrics is not None:
            latest_eval = dict(global_step=checkpoint['global_step'], **metrics)
    started = time.perf_counter()
    last_status_write = started
    status = dict(state="running", algorithm=config.algorithm, run_kind=run_kind, total_timesteps=effective_total,
                  total_iterations=nominal_iterations, global_step=global_step, iteration=start_iteration,
                  timestep_unit=timestep_unit,physical_frames=physical_frames,decision_steps=decision_steps,
                  output=str(output), best_eval=best_eval, latest_eval=latest_eval, best_fast_eval=best_fast_eval)
    write_json(output/"status.json", status)
    train_tags = training_tags(env_config.game, config.algorithm, config.sigreg_lambda > 0)
    eval_tags = evaluation_tags(env_config.game)
    reporter.publish(status, force=True)
    with SummaryWriter(log_dir=str(output/"tensorboard"), max_queue=100, flush_secs=10) as writer:
        writer.add_text("run/config", "```json\n" + json.dumps(metadata, indent=2) + "\n```", global_step)
        writer.add_text("run/summary", "```text\n" + startup_summary + "\n```", global_step)
        writer.add_scalar("baseline_random_episode_return", baseline["ep_return"], 0)

        def recovery_state():
            return dict(status, global_step=global_step, iteration=(completed_iterations if complete_episodes else decision_steps//config.batch_size),
                physical_frames=physical_frames,decision_steps=decision_steps,
                episodes=episodes, observed_clean_episodes=observed_clean_episodes,
                best_eval=best_eval, latest_eval=latest_eval, best_fast_eval=best_fast_eval, max_training_q=max_training_q,
                v_min_so_far=v_min_so_far, v_max_so_far=v_max_so_far,
                training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
                elapsed_seconds=elapsed_offset+time.perf_counter()-started,
                recent_clears=recent_clears[-50:], random_baseline=baseline)

        completed_iterations=start_iteration
        # Step at which model, optimizer and counters last agreed. Rollouts do not
        # change the model and, per decision, advance only global_step, so an
        # interrupt there resumes from this boundary.
        boundary_step, updating = global_step, False
        try:
            if transfer_provenance is not None:
                metrics=evaluate(agent.model,env_config)
                latest_eval=dict(iteration=0,global_step=0,**metrics)
                if env_config.game == 'qwop':
                    save_fast_checkpoint(output, metrics, 0,
                        lambda path: save_checkpoint(path, agent, config, env_config,
                            0, 0, metrics, recovery_state()))
                write_json(output/'initial_evaluation.json',metrics)
                from envs.qwop.html.env import is_better_qwop_evaluation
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
                    # Anneal by budget progress. Under a frame budget, iterations
                    # is an upper bound (one frame per decision), so iteration/iterations
                    # would stop near 1-1/repeat. Identical for fixed decision rollouts.
                    agent.set_learning_rate(config.learning_rate*(1-global_step/effective_total))
                completed_batches = []
                rollout_max_q = torch.tensor(max_training_q, device=device,
                                             dtype=env.dtype)
                rollout_v_min = (torch.tensor(float('inf'), dtype=env.dtype, device=device)
                                 if env_config.game == "qwop" else env.state[:, 1].min())
                rollout_v_max = (torch.tensor(float('-inf'), dtype=env.dtype, device=device)
                                 if env_config.game == "qwop" else env.state[:, 1].max())
                if complete_episodes:
                    from training.trainers.complete_episodes import collect_complete_episodes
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
                # Counters advance from here; they match the model again after the update.
                updating = True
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
                        from training.trainers.complete_episodes import sample_valid_observations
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
                else:
                    episodes += int(episode_batch[..., 0].sum())
                training_seconds += time.perf_counter()-iteration_start
                boundary_step, updating = global_step, False
                eval_due =(global_step >= next_eval_frame if next_eval_frame else
                            (iteration+1)%config.eval_interval==0)
                is_best = False
                if eval_due or finished_run:
                    reporter.phase('evaluating', global_step=global_step)
                    evaluation_start = time.perf_counter()
                    metrics = evaluate(agent.model, env_config)
                    latest_eval = dict(iteration=iteration+1, global_step=global_step, **metrics)
                    is_best = metrics["safe_frames"] > best_frames
                    if env_config.game == "struggling" and best_eval is not None:
                        is_best = (metrics["clear_rate"], metrics["mean_blocks"]) > (
                            best_eval["clear_rate"], best_eval["mean_blocks"])
                    if env_config.game == "qwop":
                        from envs.qwop.html.env import is_better_qwop_evaluation
                        is_best = is_better_qwop_evaluation(metrics, best_eval)
                    if is_best:
                        best_frames = metrics["safe_frames"]
                        best_eval = dict(iteration=iteration+1, global_step=global_step, **metrics)
                        save_checkpoint(output/"best.pt", agent, config, env_config,
                                        global_step, iteration+1, metrics, recovery_state())
                    if env_config.game == "qwop":
                        save_fast_checkpoint(output, metrics, global_step,
                            lambda path: save_checkpoint(path, agent, config, env_config,
                                global_step, iteration+1, metrics, recovery_state()))
                        if fast_metadata.exists():
                            fast_record = json.loads(fast_metadata.read_text(encoding='utf8'))
                            best_fast_eval = dict(fast_record['eval'], global_step=fast_record['global_step'])
                    save_checkpoint(output/"latest.pt", agent, config, env_config,
                                    global_step, iteration+1, metrics, recovery_state())
                    log_scalars(writer, dict(metrics, iteration=iteration+1, global_step=global_step), eval_tags, global_step)
                    evaluation_seconds += time.perf_counter()-evaluation_start
                    if next_eval_frame:
                        next_eval_frame=(global_step//evaluation_frame_interval+1)*evaluation_frame_interval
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
                row["recent_clear_rate"] = float(np.mean(recent_clears)) if recent_clears else None
                log_scalars(writer, prepare_training_row(row, config.algorithm), train_tags, global_step)
                status.update(row, best_eval=best_eval, latest_eval=latest_eval, best_fast_eval=best_fast_eval,
                    remaining_seconds_estimate=max(0,effective_total-global_step)
                        /max(row["timesteps_per_second"], 1e-9))
                if frame_budget:
                    status['total_iterations']=math.ceil(effective_total/max(global_step/(iteration+1),1))
                status["recent_clears"] = recent_clears[-50:]
                reporter.publish(status, force=eval_due or finished_run, new_best=is_best)
                # Publish progress for external completion/crash watchers.
                if eval_due or finished_run or time.perf_counter() - last_status_write >= 10:
                    write_json(output/"status.json", status)
                    last_status_write = time.perf_counter()
            save_checkpoint(output/"final.pt", agent, config, env_config,
                            global_step, completed_iterations, metrics, recovery_state())
            status.update(state="completed", best_eval=best_eval, final_eval=metrics,
                total_iterations=completed_iterations,
                elapsed_seconds=elapsed_offset + time.perf_counter()-started,
                remaining_seconds_estimate=0., completed_at=datetime.now().astimezone().isoformat())
            write_json(output/"status.json", status)
            reporter.publish(status, force=True)
            write_json(output/"results.json", dict(metadata=metadata, **status,
                                                   random_baseline=baseline))
        except BaseException as error:
            # A partial optimizer update matches no counters; keep it for inspection only.
            interrupted_state = (dict(recovery_state(), resumable=False) if updating else
                                 dict(recovery_state(), global_step=boundary_step))
            save_checkpoint(output/"interrupted.pt", agent, config, env_config,
                            interrupted_state["global_step"], interrupted_state["iteration"],
                            best_eval, interrupted_state)
            status.update(state="interrupted" if isinstance(error, KeyboardInterrupt)
                          else "failed", error=repr(error))
            write_json(output/"status.json", status)
            reporter.publish(status, force=True)
            raise
        finally:
            if hasattr(env, "close"):
                env.close()
    return status





def main():
    from training.cli_on_policy import main as cli
    return cli(train_callable=train)

if __name__=="__main__":main()
