"""Read-only engine/API timings; external dependencies live outside the project."""
import argparse
import gc
import hashlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
KEYS = [c for n in range(5) for c in itertools.combinations('qwop', n)]
TO_EXTERNAL = [KEYS.index(tuple(k for i, k in enumerate('qwop') if a & (1 << i))) for a in range(16)]


def memory():
    total = 0
    parent = psutil.Process()
    children = parent.children(recursive=True)
    for process in [parent, *children]:
        try:
            m = process.memory_info()
            total += getattr(m, 'private', m.rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return dict(private_mib=total / 2**20, children=len(children))


def external(source, deps):
    sys.path.insert(0, str(deps))
    sys.path.insert(0, str(source))
    from qwop_python.qwop_env import QWOPEnv
    return QWOPEnv


def python_envs(n, source, deps):
    cls = external(source, deps)
    envs = [cls(frames_per_step=1, hurdles_enabled=True, settle_spawn=False) for _ in range(n)]
    for env in envs:
        env.reset()
    return envs


def python_step(envs, actions):
    observations, rewards, dones = [], [], []
    for env, a in zip(envs, actions):
        obs, reward, terminated, truncated, info = env.step(TO_EXTERNAL[int(a)])
        done = terminated or truncated
        if done:
            obs, _ = env.reset()
        observations.append(obs)
        rewards.append(reward)
        dones.append(done)
    return np.stack(observations), np.asarray(rewards), np.asarray(dones)


def python_worker(pipe, n, source, deps):
    envs = python_envs(n, source, deps)
    try:
        pipe.send('ready')
        while True:
            actions = pipe.recv()
            if actions is None:
                break
            pipe.send(python_step(envs, actions))
    finally:
        for env in envs:
            env.close()
        pipe.close()


def api_case(label, n, workers, actions, args):
    started = time.perf_counter()
    baseline = memory()['private_mib']
    env = None
    processes, pipes = [], []
    envs = []
    try:
        if label == 'python':
            if workers == 1:
                envs = python_envs(n, args.external_source, args.dependencies)
                step = lambda a: python_step(envs, a)
            else:
                context = mp.get_context('spawn')
                for shard in np.array_split(np.arange(n), workers):
                    parent, child = context.Pipe()
                    process = context.Process(target=python_worker,
                        args=(child, len(shard), args.external_source, args.dependencies))
                    process.start();child.close()
                    processes.append(process);pipes.append(parent)
                for pipe in pipes:
                    if not pipe.poll(60) or pipe.recv() != 'ready':
                        raise RuntimeError('Python physics worker failed startup')
                def step(a):
                    shards = np.array_split(a, workers)
                    for pipe, shard in zip(pipes, shards):
                        pipe.send(shard)
                    replies = []
                    for pipe in pipes:
                        if not pipe.poll(60):raise RuntimeError('Python physics worker timed out')
                        replies.append(pipe.recv())
                    return tuple(np.concatenate([r[j] for r in replies]) for j in range(3))
        else:
            import torch
            torch.set_num_threads(1)
            from envs.registry import resolve_config
            from envs.qwop.html.env import VectorQWOPEnv
            config = resolve_config('qwop', task='run', qwop_workers=workers,
                qwop_worker_mode='process' if workers > 1 else 'thread', qwop_backend=label)
            env = VectorQWOPEnv(n, config, 'cpu')
            env.reset()
            step = lambda a: env.step(torch.from_numpy(a))
        step(actions[0])
        startup = time.perf_counter() - started
        for a in actions[:args.warmup]:
            step(a)
        snapshot = memory()
        samples = []
        ended = 0
        for a in actions[args.warmup:]:
            t = time.perf_counter()
            result = step(a)
            samples.append(time.perf_counter() - t)
            ended += int(result[2].sum()) if label == 'python' else int((result.terminated | result.truncated).sum())
        return dict(engine=label, envs=n, workers=workers, measured_frames=n*len(samples),
            startup_seconds=startup, seconds=sum(samples), fps=n*len(samples)/sum(samples),
            median_batch_ms=statistics.median(samples)*1000, resets_measured=ended,
            memory=snapshot, added_private_mib=snapshot['private_mib']-baseline)
    finally:
        for pipe in pipes:
            try:pipe.send(None)
            except (OSError, BrokenPipeError):pass
        for process in processes:
            process.join(15)
            if process.is_alive():process.terminate();process.join()
        for pipe in pipes:pipe.close()
        for e in envs:
            e.close()
        if env is not None:
            env.close()
        gc.collect()


def core_case(label, actions, args):
    """One-world game loop with physics/control/reset, no observation or reward."""
    if label == 'python':
        external(args.external_source, args.dependencies)
        from qwop_python.game import QWOPGame
        game = QWOPGame(verbose=False, headless=True, hurdles_enabled=True)
        game.initialize()
        game.start()
        def run(sequence):
            resets = 0
            started = time.perf_counter()
            for index, a in enumerate(sequence):
                game.controls.q_down = bool(a & 1)
                game.controls.w_down = bool(a & 2)
                game.controls.o_down = bool(a & 4)
                game.controls.p_down = bool(a & 8)
                game.update(.04)
                if game.game_state.game_ended or (index+1)%64 == 0:
                    game.reset()
                    game.start()
                    resets += 1
            return time.perf_counter()-started, resets
        run(actions[:1000])
        elapsed, resets = run(actions[1000:])
    else:
        from envs.qwop.html.env import VectorQWOPEnv
        from envs.registry import resolve_config
        env = VectorQWOPEnv(1, resolve_config('qwop', task='run', qwop_backend='chrome',
            qwop_workers=1, qwop_worker_mode='thread'), 'cpu')
        try:
            env.base.ctx.eval('globalThis.benchActions='+json.dumps(actions.tolist())+';void 0;')
            code = """(() => {let g=createGame(), resets=0;
            for(let i=0;i<1000;i++){const a=benchActions[i];
            g.QDown=!!(a&1);g.WDown=!!(a&2);g.ODown=!!(a&4);g.PDown=!!(a&8);
            updateGame(g);if(g.gameEnded||(i+1)%64===0)g=createGame();}
            const t=performance.now();
            for(let i=1000;i<benchActions.length;i++){const a=benchActions[i];
            g.QDown=!!(a&1);g.WDown=!!(a&2);g.ODown=!!(a&4);g.PDown=!!(a&8);
            updateGame(g);if(g.gameEnded||(i-999)%64===0){g=createGame();resets++;}}
            return {seconds:(performance.now()-t)/1000,resets};})()"""
            result = env.base.ctx.eval(code)
            elapsed, resets = result['seconds'], result['resets']
        finally:
            env.close()
    return dict(engine=label, scope='game loop without reward/observation/step IPC; force reset every64 frames to prevent idle/sleep domination',
                frames=len(actions)-1000, seconds=elapsed, fps=(len(actions)-1000)/elapsed, resets=resets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--external-source', type=Path, required=True)
    parser.add_argument('--dependencies', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--warmup', type=int, default=160)
    parser.add_argument('--batches', type=int, default=320)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(937)
    actions = rng.integers(0, 16, (args.warmup+args.batches, 128), dtype=np.int64)
    core_actions = rng.integers(0, 16, 9000, dtype=np.int64)
    report = dict(scope='Physical frames/s, action repeat1, random key masks seed937, hurdle on, settle off, rendering off. API variants keep their own rewards/observations; Python multiworker is this experimental batched runner, not SB3 SubprocVecEnv. Engines follow different trajectories; reset counts reported. No model/optimizer/training.',
        source_commit='0105698b0c9100878b3b08b63365c23efdebe46a', python=sys.version,
        cpu=dict(logical=psutil.cpu_count(), physical=psutil.cpu_count(logical=False)),
        action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(), core=[], api=[])
    def save():
        (args.output/'results.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    for index in range(args.rounds):
        for label in (['python','chrome'] if index%2==0 else ['chrome','python']):
            row=core_case(label, core_actions, args)
            row['round']=index+1
            report['core'].append(row);save();print('CORE',json.dumps(row),flush=True)
    variants=[('python',1,1),('chrome',1,1),('python',128,1),('chrome',128,1),
              ('embedded',128,1),('python',128,6),('chrome',128,6)]
    for index in range(args.rounds):
        for label,n,workers in variants if index%2==0 else reversed(variants):
            row=api_case(label,n,workers,actions[:,:n].copy(),args)
            row['round']=index+1
            report['api'].append(row);save();print('API',json.dumps(row),flush=True)
    print(args.output/'results.json',flush=True)


if __name__ == '__main__':
    main()
