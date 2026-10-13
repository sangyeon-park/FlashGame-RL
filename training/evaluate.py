"""Greedy model-only evaluation with the checkpoint's stored game and settings."""

from runtime.paths import PROJECT_ROOT, resource_path

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from configs.schema import EnvConfig
from models.mlp import build_model
from training.evaluation import evaluate
from training.checkpoints import write_json


def builtin_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--eval-seed", type=int, default=10001, help="Struggling evaluation pattern seed")
    parser.add_argument("--random-policy", action="store_true")
    parser.add_argument("--qwop-backend", choices=("chrome", "embedded", "node"),
                        help="Override the checkpoint's saved QWOP runtime; chrome matches the installed original game")
    parser.add_argument("--qwop-workers", type=int, help="Override Chrome physics worker shard count")
    parser.add_argument("--qwop-worker-mode", choices=("thread", "process"),
                        help="Override Chrome physics thread/process execution")
    parser.add_argument('--qwop-action-repeat',type=int,choices=(1,2),default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    from envs.registry import resolve_config, game_definition
    from training.checkpoints import checkpoint_env_config
    env_config = resolve_config(checkpoint["env_config"].get("game","walk-the-stork"),checkpoint_env_config(checkpoint))
    if args.qwop_backend is not None:
        if env_config.game != 'qwop':
            parser.error('--qwop-backend is only valid for QWOP')
        env_config = replace(env_config, qwop_backend=args.qwop_backend)
        if args.qwop_backend != 'chrome' and args.qwop_workers is None:
            env_config = replace(env_config, qwop_workers=1)
        if args.qwop_backend != 'chrome' and args.qwop_worker_mode is None:
            env_config = replace(env_config, qwop_worker_mode='thread')
    if args.eval_episodes is not None:
        env_config = replace(env_config, eval_episodes=args.eval_episodes)
    if args.qwop_workers is not None:
        if env_config.game != 'qwop':
            parser.error('--qwop-workers is only valid for QWOP')
        env_config = replace(env_config, qwop_workers=args.qwop_workers)
    if args.qwop_worker_mode is not None:
        if env_config.game != 'qwop':
            parser.error('--qwop-worker-mode is only valid for QWOP')
        env_config = replace(env_config, qwop_worker_mode=args.qwop_worker_mode)
    if args.qwop_action_repeat is not None:
        if env_config.game!='qwop':
            parser.error('--qwop-action-repeat is only valid for QWOP')
        env_config=replace(env_config,qwop_action_repeat=args.qwop_action_repeat,
                           qwop_repeat_discount=config['gamma'])
    env_config.validate()
    if env_config.game == "qwop":
        from training.evaluators.qwop import evaluate_qwop
        metrics = evaluate_qwop(model, env_config, args.random_policy, args.eval_seed)
    elif env_config.game == "struggling":
        from training.evaluators.struggling import evaluate_struggling
        metrics = evaluate_struggling(model, env_config, args.random_policy, args.eval_seed)
    elif env_config.game not in ("walk-the-stork","struggling","qwop"):
        metrics=game_definition(env_config.game).evaluate(model,env_config,random_policy=args.random_policy,seed=args.eval_seed)
    else:
        if args.eval_seed != 10001 or args.eval_episodes not in (None, 1):
            parser.error("walk-the-stork evaluation supports one deterministic episode")
        metrics = evaluate(model, env_config, args.random_policy)
    report = dict(checkpoint=str(args.checkpoint.resolve()),
        evaluation_env_config=env_config.to_dict(),
        checkpoint_global_step=checkpoint["global_step"], evaluation=metrics,
        originally_saved_evaluation=checkpoint["eval"],
        parameter_count=sum(p.numel() for p in model.parameters()))
    if args.output is not None:
        write_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    from flashgame_rl.extensions import load_cli_plugins
    load_cli_plugins()
    import sys
    if any(arg in ('-h','--help') for arg in sys.argv[1:]):return builtin_main()
    selection=argparse.ArgumentParser(add_help=False)
    selection.add_argument('checkpoint',type=Path)
    args,_=selection.parse_known_args()
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    from algorithms.registry import algorithm_definition
    return algorithm_definition(checkpoint['config'].get('algorithm','pqn')).evaluate_main()

if __name__ == "__main__":
    main()
