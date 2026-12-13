"""Finite original-update parity, reset/isolation/clock and bytecode-source audits."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from .build import ROOT, SHA256
from .runtime import ClopRunner


def source_audit():
    from runtime.paths import PROJECT_ROOT
    tools = PROJECT_ROOT/'.proof-deps/ffdec'
    java = next((tools/'jre').glob('**/bin/java.exe'))
    destination = ROOT/'assets/training_export'
    with (ROOT/'assets/audit_export.log').open('w', encoding='utf-8') as log:
        subprocess.run([str(java), '-jar', str(tools/'ffdec.jar'), '-export', 'script',
            str(destination), str(ROOT/'assets/training.swf')], check=True, stdout=log, stderr=log)
    original = ROOT/'assets/original/scripts'
    exported = destination/'scripts'
    paths = [p.relative_to(original) for directory in ('nape', 'zpp_nape') for p in (original/directory).rglob('*.as')]
    paths += [Path('Effector.as'), Path('PhysicsData.as')]
    changed = [p.as_posix() for p in paths if (original/p).read_bytes() != (exported/p).read_bytes()]
    if changed:
        raise AssertionError(f'Original physics source changed: {changed}')
    from games.qwop.flash.build import method_span
    checked = []
    for filename, signature in (
        ('Horse.as', 'override public function update()'),
        ('Horse.as', 'public function reach()'),
        ('Horse.as', 'public function calculateAngles()'),
        ('PlayState.as', 'override public function update()'),
        ('org/flixel/FlxGame.as', 'protected function step()'),
        ('org/flixel/FlxGame.as', 'protected function update()')):
        a, b = [(folder/filename).read_text(encoding='utf-8') for folder in (original, exported)]
        sa, ea = method_span(a, signature)
        sb, eb = method_span(b, signature)
        # FFDec may choose another register/local-variable name after recompiling.
        import re
        normalize = lambda s: re.sub(r'\s+', '', s)
        if normalize(a[sa:ea]) != normalize(b[sb:eb]):
            raise AssertionError(f'Original method changed: {filename} {signature}')
        checked.append(filename+': '+signature)
    return dict(unchanged_physics_classes=len(paths), original_methods=checked,
        scope='identical FFDec exports, not a bytewise AVM2 instruction proof')


def validate(output, *, frames=96, audit_sources=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    result = dict(original_sha256=SHA256, frames_per_sequence=frames,
        provenance=json.loads((ROOT/'assets/provenance.json').read_text(encoding='utf-8')))
    if audit_sources:
        result['source_audit'] = source_audit()
    rng = np.random.default_rng(123)
    count = 20
    reference = target = None
    transitions = 0
    started = time.perf_counter()
    try:
        reference = ClopRunner(count, limit=frames+1, autoreset=False, reference=True)
        target = ClopRunner(count, limit=frames+1, autoreset=False)
        np.testing.assert_array_equal(reference.initial, target.initial)
        active = np.ones(count, dtype=bool)
        lengths = np.zeros(count, dtype=int)
        traces = []
        for frame in range(frames):
            masks = np.r_[np.arange(16), rng.integers(0, 16, 4)]
            a = reference.step(masks, active)
            b = target.step(masks, active)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)
            lengths += active
            transitions += int(active.sum())
            traces.append(b[1].copy())
            active &= (b[2][:, 1] == 0) & (b[2][:, 2] == 0)
            if frame % 16 == 0:
                print(json.dumps(dict(parity_frame=frame+1, transitions=transitions)), flush=True)
        np.savez_compressed(output/'original_update_parity.npz', observations=np.stack(traces), lengths=lengths)
        result['parity'] = dict(transitions=transitions, lengths=lengths.tolist(),
            exact_float32_observations_and_stats=True, held_masks=list(range(16)), random_sequences=4,
            scope='same original Nape in Ruffle; original FlxGame.step/update vs synchronous PlayState.update')
    finally:
        for runner in (reference, target):
            if runner:
                runner.close()
    runner = single = None
    try:
        runner = ClopRunner(3, limit=8, autoreset=True)
        single = ClopRunner(1, limit=8, autoreset=True)
        initial = runner.initial.copy()
        for frame in range(8):
            obs, final, stats = runner.step([1, 8, 3], [1, 0, 1])
            solo = single.step([1])
            for batched, isolated in zip((obs, final, stats), solo):
                np.testing.assert_array_equal(batched[0], isolated[0])
            np.testing.assert_array_equal(obs[1], initial[1])
            assert stats[1, 0] == 0 and stats[1, 3] == 0
        assert stats[0, 2] == 1 and stats[0, 3] == 8
        np.testing.assert_array_equal(obs, initial)
        assert not np.array_equal(final[0], obs[0])
        np.testing.assert_array_equal(runner.reset(), initial)
        time.sleep(.2)
        _, frozen, stats = runner.step([0, 0, 0], [0, 0, 0])
        np.testing.assert_array_equal(frozen, initial)
        result['lifecycle'] = dict(fresh_reset=True, same_step_final_observation=True,
            independent_worlds=True, inactive_freeze=True, no_wall_clock_progress=True,
            time_limit_is_truncation=True)
    finally:
        for item in (runner, single):
            if item:
                item.close()
    result['elapsed_seconds'] = time.perf_counter()-started
    (output/'validation.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=96)
    parser.add_argument('--audit-sources', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    validate(args.output, frames=args.frames, audit_sources=args.audit_sources)
