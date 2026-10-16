"""PPO/PQN arguments and resolved configuration, separate from the update loop."""
import argparse
import json
import sys
from pathlib import Path
from dataclasses import replace
import torch
from configs.schema import PQNConfig,PPOConfig,EnvConfig
from runtime.paths import PROJECT_ROOT,resource_path
from training.trainers.on_policy import resolve_output
ROOT=PROJECT_ROOT
def main(*, train_callable=None):
    if train_callable is not None:
        train = train_callable
    else:
        from training.trainers.on_policy import train
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--algorithm", choices=("pqn", "ppo"), default="pqn")
    selected, _ = selection.parse_known_args()
    resume_parser=argparse.ArgumentParser(add_help=False)
    resume_parser.add_argument('--resume',type=Path)
    resume_args,_=resume_parser.parse_known_args()
    saved=None
    if resume_args.resume is not None:
        from training.checkpoints import load_checkpoint
        saved=load_checkpoint(resume_args.resume)
        if not any(a=='--algorithm' or a.startswith('--algorithm=') for a in sys.argv[1:]):
            selected.algorithm=saved['config'].get('algorithm','pqn')
            selection.set_defaults(algorithm=selected.algorithm)
    config_type=PPOConfig if selected.algorithm=='ppo' else PQNConfig
    from dataclasses import fields
    allowed = {field.name for field in fields(config_type)}
    defaults=config_type(**{key: value for key, value in saved['config'].items() if key in allowed}) if saved is not None else config_type()
    parser = argparse.ArgumentParser(parents=[selection])
    from models.registry import MODELS
    parser.add_argument('--model',choices=tuple(MODELS),default=defaults.model)
    parser.add_argument("--total-timesteps", type=int, required=True)
    parser.add_argument("--game", choices=("walk-the-stork", "struggling", "qwop"), default=saved['env_config'].get('game','walk-the-stork') if saved else "walk-the-stork")
    parser.add_argument('--humanoid-time-cost',dest='qwop_humanoid_time_cost',type=float,default=None,help=f'humanoid+time cost per physical frame (default {EnvConfig.qwop_humanoid_time_cost:g})')
    parser.add_argument('--qwop-run-speed-baseline',type=float,default=None,
                        help='humanoid+speed baseline a in a+(1-a)*clip(v/V)^2 (default .02)')
    parser.add_argument('--task',help='Named QWOP reward task; defaults to the saved/default environment config')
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
    parser.add_argument('--progress-interval', type=float, default=10., help='Seconds between console status reports (default: 10); evaluation results print immediately')
    parser.add_argument('--progress', action=argparse.BooleanOptionalAction, default=True, help='Print progress, ETA, latest evaluation and best model (also in redirected logs)')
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
    parser.add_argument("--env-config", type=Path, default=None if saved else resource_path('RL/approved_env.json'))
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
    parser.add_argument('--qwop-completion-q-bounds',action='store_true',default=getattr(defaults,'qwop_completion_q_bounds',False),
                        help='PQN only: finite gamma1 completion return bounds, scale1')
    for name in ("gae_lambda", "clip_coef", "ent_coef", "vf_coef", "target_kl"):
        parser.add_argument("--" + name.replace("_", "-"), type=float,
                            default=getattr(defaults, name, None), help="PPO only; default: %(default)s")
    for name in ("norm_adv", "clip_vloss"):
        parser.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction,
                            default=getattr(defaults, name, None), help="PPO only; default: %(default)s")
    args = parser.parse_args()
    import math
    if not math.isfinite(args.progress_interval) or args.progress_interval <= 0:
        parser.error('--progress-interval must be finite and positive')
    torch.set_num_threads(1)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    common = dict(model=args.model, seed=args.seed,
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
        if args.qwop_completion_q_bounds:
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
                      qwop_completion_q_bounds=args.qwop_completion_q_bounds)
    config = replace(defaults, **common)
    if args.qwop_completion_q_bounds:
        if args.game!='qwop':parser.error('QWOP Q bounds require --game qwop')
        config=replace(config,observation_dim=288,action_dim=16)
    try:
        config.validate()
    except ValueError as error:
        parser.error(str(error))
    if args.game == "qwop" and args.env_config == resource_path('RL/approved_env.json'):
        args.env_config = resource_path('RL/qwop_env.json')
    from training.checkpoints import checkpoint_env_config
    env_config = checkpoint_env_config(saved) if saved and args.env_config is None else EnvConfig(**json.loads(args.env_config.read_text(encoding="utf-8")))
    env_config = replace(env_config, game=args.game)
    if args.task is not None:
        from envs.registry import resolve_config
        env_config=resolve_config(args.game,env_config,task=args.task)
    if args.game == 'qwop':
        if args.qwop_humanoid_time_cost is not None:
            env_config=replace(env_config,qwop_humanoid_time_cost=args.qwop_humanoid_time_cost)
        if args.qwop_run_speed_baseline is not None:
            env_config=replace(env_config,qwop_run_speed_baseline=args.qwop_run_speed_baseline)
        env_config = replace(env_config, qwop_backend=args.qwop_backend or env_config.qwop_backend)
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
    elif any(v is not None for v in (args.qwop_backend,args.qwop_workers,args.qwop_worker_mode,args.qwop_action_repeat,args.qwop_humanoid_time_cost,args.qwop_run_speed_baseline)):
        parser.error('QWOP runtime options are only valid for QWOP')
    try:
        env_config.validate()
        env_config.validate_training_objective(config)
    except ValueError as error:
        parser.error(str(error))
    if args.game == "struggling" and args.env_config == resource_path('RL/approved_env.json'):
        env_config = replace(env_config, eval_episodes=16)
    kwargs = dict(baseline_episodes=args.baseline_episodes, progress_interval=args.progress_interval, show_progress=args.progress)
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
                  f"mean return {best['ep_return']:.6f}" if env_config.game == "qwop" and env_config.humanoid_reward else
                  f"{best['finish_time_seconds']:.3f}s clean finish" if env_config.game == "qwop" else
                  f"{best['safe_frames']:,} safe frames")
    print(f"Completed | steps={result['global_step']:,} | "
          f"elapsed={result['elapsed_seconds']/60:.1f} min | "
          f"best={best_label} | "
          f"final={result['final_eval']['safe_frames']:,} safe frames", flush=True)

