"""Fixed-tape environment throughput: direct Node versus native C++ CLOP workers."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from envs.registry import make_tensor_env


def run(output, *, num_envs=128, warmup=8, timed=128, repeats=3, cases=None):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    os.environ['CLOP_SWEEP_OPT'] = '2'
    tape = np.random.default_rng(971).integers(0, 16, (warmup + timed, num_envs), dtype=np.int64)
    cases = cases or [('direct', 6), ('native', 6), ('native', 12)]
    report = dict(num_envs=num_envs, warmup=warmup, timed_batches=timed, repeats=repeats, tape_seed=971, torch_threads=1,
                  protocol='Same random action tape; environment steps only (physics, controller, reward, observations, '
                           'transport, autoreset). Excludes startup, policy inference and PPO updates.', rows=[])
    for repetition in range(repeats):
        for backend, workers in cases[repetition % len(cases):] + cases[:repetition % len(cases)]:
            env = make_tensor_env('clop', num_envs, backend=backend, workers=workers)
            try:
                env.reset()
                for actions in tape[:warmup]: env.step(actions)
                started = time.perf_counter()
                for actions in tape[warmup:]: env.step(actions)
                seconds = time.perf_counter() - started
                row = dict(backend=backend, workers=workers, repetition=repetition, seconds=seconds,
                           transitions_per_second=timed * num_envs / seconds)
                report['rows'].append(row); print(json.dumps(row), flush=True)
                (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            finally:
                env.close()
    report['summary'] = {f'{backend}_{workers}': float(np.median([r['transitions_per_second'] for r in report['rows']
                         if (r['backend'], r['workers']) == (backend, workers)])) for backend, workers in cases}
    report['passed'] = True
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['summary'], indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--case', action='append', help='backend:workers, repeatable (default direct:6 native:6 native:12)')
    args = parser.parse_args()
    cases = [(c.split(':')[0], int(c.split(':')[1])) for c in args.case] if args.case else None
    run(args.output, repeats=args.repeats, cases=cases)
