"""Bitwise native-versus-direct parity over identical action tapes, autoresets and inactive rows."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from .direct_runtime import DirectRunner
from .native_runtime import NativeRunner


def compare(num_envs, steps, limit, seed, inactive):
    rng = np.random.default_rng(seed)
    direct = native = None
    try:
        direct = DirectRunner(num_envs, limit=limit)
        native = NativeRunner(num_envs, limit=limit)
        if not np.array_equal(direct.initial, native.initial):
            return dict(passed=False, first_mismatch=dict(step=0, field='initial'))
        digest = hashlib.sha256(direct.initial.tobytes())
        episodes = successes = deaths = 0
        timing = dict(direct=0., native=0.)
        for step in range(steps):
            # Sticky random key masks: holds produce sustained gaits, changes produce presses/releases.
            if step == 0 or rng.random() < .25:
                actions = rng.integers(0, 16, num_envs)
            active = (rng.random(num_envs) >= inactive).astype(np.uint8)
            started = time.perf_counter(); a = direct.step(actions, active); timing['direct'] += time.perf_counter() - started
            started = time.perf_counter(); b = native.step(actions, active); timing['native'] += time.perf_counter() - started
            for name, x, y in zip(('obs', 'final_obs', 'stats'), a, b):
                if not np.array_equal(x, y):
                    row, column = np.argwhere(x != y)[0]
                    return dict(passed=False, first_mismatch=dict(step=step + 1, field=name, env=int(row), column=int(column),
                        direct=float(x[row, column]), native=float(y[row, column])))
                digest.update(x.tobytes())
            stats = a[2]
            done = (stats[:, 1] != 0) | (stats[:, 2] != 0)
            episodes += int(done.sum()); successes += int((done & (stats[:, 7] != 0)).sum())
            deaths += int((stats[:, 1] != 0).sum() - (done & (stats[:, 7] != 0)).sum())
        return dict(passed=True, transitions=steps * num_envs, completed_episodes=episodes, terminated_by_game=deaths,
                    successes=successes, sha256=digest.hexdigest(), seconds=timing)
    finally:
        for runner in (direct, native):
            if runner is not None: runner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--envs', type=int, default=8)
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--limit', type=int, default=900)
    parser.add_argument('--seed', type=int, default=20261030)
    parser.add_argument('--inactive', type=float, default=.05)
    args = parser.parse_args()
    report = dict(protocol='Same Python pipe protocol, same actions/active masks; every obs/final_obs/stats array compared bitwise',
                  scope='Finite tape evidence, not a proof for all states', **{**vars(args), 'output': str(args.output)})
    report.update(compare(args.envs, args.steps, args.limit, args.seed, args.inactive))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
