"""Compare the mathematical transition with independently recorded Ruffle states."""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import json
from pathlib import Path

import numpy as np

from configs.schema import EnvConfig
from envs.struggling.env import MODE_NAMES, VectorStrugglingEnv


def verify(log, pattern=(2, 2, 1, 3, 1, 2, 2), events=None, terrain_only=False):
    events = {55: 1, 56: 0, 60: 1, 80: 0} if events is None else events
    states, death_frames, finish_frames = {}, [], []
    for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
        if "STRUGGLE_AFTER," not in line:
            continue
        fields = line.split("STRUGGLE_AFTER,", 1)[1].split(",")
        frame, callback = int(fields[0]), fields[1]
        if frame:
            states[frame] = fields[2:]
        if callback == "gameOver":
            death_frames.append(frame)
        if callback == "goFinish":
            finish_frames.append(frame)
    env = VectorStrugglingEnv(1, EnvConfig(.01, -1., "divide_100", "float64", None, None, 16,
                                         game="struggling"), seed=1, fixed_pattern=pattern)
    errors, maximum_error, button = [], 0., 0
    fields = ("y", "dy", "mode", "click", "tx", "ty", "level", "count", "nextway", "rotation")
    for frame in range(1, max(states) + 1):
        button = events.get(frame, button)
        result = env.step(np.array([button]), autoreset=False)
        row = states[frame]
        for i, field in enumerate(fields):
            if terrain_only and field not in ("level", "count", "nextway"):
                continue
            if row[i] == "undefined":
                continue
            actual = getattr(env, field)[0]
            if field == "mode":
                matches = MODE_NAMES[actual] == row[i]
            elif field == "click":
                matches = bool(actual) == (row[i] == "true")
            else:
                error = abs(float(actual) - float(row[i]))
                maximum_error = max(maximum_error, error)
                matches = error < 1e-9
            if not matches:
                errors.append(dict(frame=frame, field=field, model=str(actual), engine=row[i]))
        blocks = [b.split(":") for b in row[10].split(";")]
        if [int(b[0]) for b in blocks] != env.block_types[0].tolist():
            errors.append(dict(frame=frame, field="block_types"))
        maximum_error = max(maximum_error, float(np.max(np.abs(
            np.array([float(b[1]) for b in blocks])-env.block_x[0]))))
        queue = [int(q) for q in row[11].split(":") if q]
        if queue != env.queue[0, :env.queue_length[0]].tolist():
            errors.append(dict(frame=frame, field="queue"))
        if bool(result.terminated[0]) != (frame in death_frames or frame in finish_frames):
            errors.append(dict(frame=frame, field="termination"))
    return dict(passed=not errors and maximum_error < 1e-9,
        compared_frames=len(states), maximum_numeric_error=maximum_error,
        death_frames=death_frames, finish_frames=finish_frames, errors=errors[:30], error_count=len(errors),
        scope=("Terrain only: original-start flat-pattern Ruffle trace; level/count/scroll, six blocks, queued ending, finish entry. Character inputs excluded."
               if terrain_only else
               "Original-start fixed-pattern Ruffle trace; input, jump, catch, attached rope, spin, landing, death. Not a stochastic-map or full-ending equivalence proof."))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=Path("measurements/struggling_probe/stdout.log"))
    parser.add_argument("--output", type=Path, default=Path("measurements/struggling_probe/verification.json"))
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--terrain-only", action="store_true")
    args = parser.parse_args()
    scenario = json.loads(args.scenario.read_text(encoding="utf-8")) if args.scenario else None
    report = (verify(args.log, scenario["pattern"], {int(k): v for k, v in scenario["events"].items()}, args.terrain_only)
              if scenario else verify(args.log, terrain_only=args.terrain_only))
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
