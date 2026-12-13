"""Unified training CLI, retaining algorithm-specific defaults."""
import argparse
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from algorithms.registry import ALGORITHMS, validate_combination
from runtime.paths import RUNS_ROOT


def replay_main():
    selection=argparse.ArgumentParser(add_help=False)
    selection.add_argument('--algorithm',choices=tuple(ALGORITHMS),default='pqn')
    selection.add_argument('--game',default='walk-the-stork')
    selected,_=selection.parse_known_args()
    try:validate_combination(selected.algorithm,selected.game)
    except ValueError as error:selection.error(str(error))
    if selected.algorithm in ('pqn','ppo'):
        from training.trainers.on_policy import main as on_policy_main
        return on_policy_main()
    from configs.off_policy import SACConfig,FastConfig
    from envs.registry import resolve_config
    import torch
    defaults=SACConfig() if selected.algorithm=='sac' else FastConfig() if selected.algorithm=='flashsac_discrete' else FastConfig.td3()
    parser=argparse.ArgumentParser(parents=[selection],description='Replay-based QWOP training with existing update/replay defaults.')
    parser.add_argument('--total-timesteps',type=int,required=True)
    parser.add_argument('--env-config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    parser.add_argument('--progress-interval',type=float,default=10.)
    parser.add_argument('--progress',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--resume',type=Path)
    from models.registry import MODELS
    parser.add_argument('--model',default=None,choices=tuple(MODELS))
    parser.add_argument('--task',default=None)
    parser.add_argument('--humanoid-time-cost',dest='qwop_humanoid_time_cost',type=float,default=None)
    parser.add_argument('--qwop-workers',type=int)
    parser.add_argument('--qwop-worker-mode',choices=('thread','process'))
    for field in fields(defaults):
        if field.name in ('algorithm','model','total_timesteps','observation_dim','action_dim'):continue
        value=getattr(defaults,field.name);flag='--'+field.name.replace('_','-')
        if isinstance(value,bool):parser.add_argument(flag,action=argparse.BooleanOptionalAction,default=value)
        else:parser.add_argument(flag,type=type(value),default=value)
    args=parser.parse_args()
    import math
    if not math.isfinite(args.progress_interval) or args.progress_interval <= 0:
        parser.error('--progress-interval must be finite and positive')
    if args.resume is not None:parser.error('Resume is currently supported by PPO/PQN only')
    expected={'sac':'mlp','flashsac_discrete':'flash_mlp','fasttd3_keys':'fasttd3_mlp'}[args.algorithm]
    from models.registry import model_definition
    expected=args.model or expected
    try:model_definition(expected,args.algorithm)
    except ValueError as error:parser.error(str(error))
    kwargs={name:getattr(args,name) for name in ('qwop_workers','qwop_worker_mode','qwop_humanoid_time_cost') if getattr(args,name) is not None}
    env=resolve_config(args.game,args.env_config,task=args.task,**kwargs)
    config=replace(defaults,**{f.name:getattr(args,f.name) for f in fields(defaults) if hasattr(args,f.name)})
    from envs.registry import game_definition
    dim, actions = game_definition(args.game).dimensions(env)
    config=replace(config,observation_dim=dim,action_dim=actions)
    config.validate();env.validate_training_objective(config)
    if env.qwop_action_repeat!=1:
        parser.error('Replay algorithms currently support QWOP with 16 actions, repeat1')
    if args.algorithm=='sac' and not env.finite_qwop_task:
        parser.error('The SAC baseline requires a finite QWOP task')
    if getattr(config,'completion_aligned',False) and not env.completion_time_objective:
        parser.error('Completion-aligned FlashSAC requires a finite completion task')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():parser.error('CUDA requested but unavailable')
    output=args.output or RUNS_ROOT/args.game/f'{args.algorithm}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    from training.trainers.replay import train
    return train(config,env,output,device,model_name=expected,
                 progress_interval=args.progress_interval,show_progress=args.progress)


def merge_version_argument(argv=None):
    """Fold ``--version V`` into ``--game``: ``--game qwop --version flash`` becomes ``--game qwop/flash``.

    Every trainer parses ``--game`` itself, so the registered version ID is passed on in place.
    """
    import sys
    argv = sys.argv if argv is None else argv
    picker = argparse.ArgumentParser(add_help=False)
    picker.add_argument('--game', default='walk-the-stork')
    picker.add_argument('--version')
    selected, _ = picker.parse_known_args(argv[1:])
    from envs.registry import game_spec
    try:
        game = game_spec(selected.game, selected.version).id
    except ValueError as error:
        picker.error(str(error))
    rest, skip = [argv[0]], False
    for token in argv[1:]:
        if skip:
            skip = False
        elif token == '--version':
            skip = True
        elif not token.startswith('--version='):
            rest.append(token)
    if '--game' in rest:
        rest[rest.index('--game') + 1] = game
    elif any(token.startswith('--game=') for token in rest):
        rest = [f'--game={game}' if token.startswith('--game=') else token for token in rest]
    elif game != 'walk-the-stork':
        rest += ['--game', game]
    argv[:] = rest
    return game


def main():
    from flashgame_rl.extensions import load_cli_plugins
    load_cli_plugins()
    merge_version_argument()
    selection=argparse.ArgumentParser(add_help=False)
    selection.add_argument('--algorithm',choices=tuple(ALGORITHMS),default='pqn')
    selection.add_argument('--game',default='walk-the-stork')
    args,_=selection.parse_known_args()
    try:validate_combination(args.algorithm,args.game)
    except ValueError as error:selection.error(str(error))
    from algorithms.registry import algorithm_definition
    return algorithm_definition(args.algorithm).train_main()

if __name__=='__main__':main()
