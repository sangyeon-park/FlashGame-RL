"""Public command router; listing does not initialize simulators or models."""
import argparse
import json
import sys


def main():
    parser=argparse.ArgumentParser(prog='flashgame-rl',description='Gymnasium games and reinforcement learning')
    parser.add_argument('command',choices=('train','evaluate','list','fetch-qwop','fetch-pikachu','fetch-clop'))
    args=parser.parse_args(sys.argv[1:2])
    remaining=sys.argv[2:]
    from flashgame_rl.extensions import load_cli_plugins
    sys.argv=[sys.argv[0],*remaining]
    load_cli_plugins()
    remaining=sys.argv[1:]
    if args.command=='list':
        from envs.registry import GAMES, VERSIONS
        from algorithms.registry import ALGORITHM_DEFINITIONS
        from models.registry import MODELS
        games={}
        for game,versions in VERSIONS.items():
            entry=dict(vars(GAMES[game]))
            if len(versions)>1 or 'default' not in versions:
                entry=dict(id=game,gym_id=entry['gym_id'],default_version=next(iter(versions)))
                entry['versions']={version:{k:v for k,v in vars(GAMES[key]).items() if k not in ('gym_id','version')}|dict(id=key)
                                   for version,key in versions.items()}
            else:
                entry.pop('version',None)
            games[game]=entry
        print(json.dumps(dict(games=games,
                              algorithms={name:tuple(game for game in GAMES if definition.supports(game)) for name,definition in ALGORITHM_DEFINITIONS.items()},models={name:definition.supported_algorithms for name,definition in MODELS.items()}),indent=2))
        return
    sys.argv=[sys.argv[0],*remaining]
    if args.command=='train':
        from training.train import main as run
    elif args.command=='evaluate':
        from training.evaluate import main as run
    elif args.command=='fetch-qwop':
        from tools.benchmark.fetch_qwop import main as run
    elif args.command=='fetch-clop':
        from games.clop.fetch import main as run
    else:
        from games.pikachu_volleyball.fetch import main as run
    result=run()
    return result if isinstance(result,int) else None
