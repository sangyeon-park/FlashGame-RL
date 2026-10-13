"""Deterministic model comparison, not a proof of maximum game survival."""
import csv
import time
from pathlib import Path
from survival_model import StorkState, step
from survival_policy import OneStepMpcPolicy, ExhaustiveMpcPolicy, BeamSearchPolicy


def main():
    output = Path('measurements/horizon_comparison.csv')
    output.parent.mkdir(exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=['policy', 'frames', 'nominal_seconds',
            'distance_m', 'alive_at_limit', 'input_scale', 'compute_seconds'])
        writer.writeheader()
        policies = [('one_step_center', OneStepMpcPolicy())]
        policies += [(f'exhaustive_{h}', ExhaustiveMpcPolicy(h)) for h in (2, 3)]
        policies += [(f'beam_{h}_width24', BeamSearchPolicy(h,24)) for h in (5, 8)]
        for name, policy in policies:
            state = StorkState()
            distance_pixels = speed = 0.0
            started = time.perf_counter()
            for _ in range(180000):
                distance_pixels += speed
                speed = state.input_scale * 3
                state = step(state, policy.act(state))
                if not state.alive:
                    break
            row = dict(policy=name, frames=state.frame,
                nominal_seconds=state.elapsed_seconds, distance_m=int(distance_pixels*3/550),
                alive_at_limit=state.alive, input_scale=state.input_scale,
                compute_seconds=time.perf_counter()-started)
            writer.writerow(row)
            file.flush()
            print(row, flush=True)


if __name__ == '__main__':
    main()
