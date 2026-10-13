"""Analyze recorded game states only; never launch a game or simulation."""
import argparse
import csv
import json
import math
from pathlib import Path


def analyze(folder, target):
    run_metadata = json.loads((folder/'run.json').read_text(encoding='utf-8')) if (folder/'run.json').exists() else {}
    injected = bool(run_metadata.get('build_metadata', {}).get('resume_diagnostic'))
    episodes = {}
    with (folder/'states.csv').open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            key = row['episode']
            e = episodes.setdefault(key, dict(rows=0, last_frame=0, gaps=0,
                max_displayed_m=0, max_safe_m=0, fell=False, wall_ms=0,
                peak_angle_prediction_error=0., peak_velocity_prediction_error=0.,
                invalid_rows=0, final_state=None))
            e['rows'] += 1
            frame = int(row['frame'])
            if frame != e['last_frame'] + 1:
                e['gaps'] += 1
            e['last_frame'] = frame
            e['wall_ms'] = int(row['wall_ms'])
            distance = int(row['distance_m'])
            e['max_displayed_m'] = max(e['max_displayed_m'], distance)
            e['final_state'] = row
            if row['going'] == 'no':
                e['fell'] = True
                continue
            try:
                b, v, outer, q, a, after_b, after_v = [float(row[name]) for name in
                    ('angle_before', 'velocity_before', 'outer_before', 'input_scale',
                     'action', 'angle_after', 'velocity_after')]
                if not all(math.isfinite(x) for x in (b, v, outer, q, a, after_b, after_v)):
                    raise ValueError('nonfinite state')
            except ValueError:
                e['invalid_rows'] += 1
                continue
            predicted_v = v + a*q
            predicted_v += outer*q/100
            predicted_b = math.fmod(b+predicted_v,360.)
            if predicted_b < -180:predicted_b += 360
            elif predicted_b > 180:predicted_b -= 360
            e['peak_angle_prediction_error'] = max(e['peak_angle_prediction_error'], abs(after_b-predicted_b))
            e['peak_velocity_prediction_error'] = max(e['peak_velocity_prediction_error'], abs(after_v-predicted_v))
            if -110 <= b <= 80 and -110 <= after_b <= 80:
                e['max_safe_m'] = max(e['max_safe_m'], distance)
    for e in episodes.values():
        e['observed_updates_per_wall_second'] = e['last_frame']/(e['wall_ms']/1000) if e['wall_ms'] else None
        e['target_observed_safe'] = e['max_safe_m'] >= target
        e['continuous_log'] = e['gaps'] == 0 and e['invalid_rows'] == 0
        e['verdict'] = ('target_verified_in_this_logged_run' if e['target_observed_safe'] and e['continuous_log'] else
                        'incomplete_or_invalid_log' if not e['continuous_log'] else
                        'fell_before_target' if e['fell'] else 'incomplete_run_target_not_yet_observed')
        if injected:e['verdict']='injected_state_diagnostic_NOT_distance_record'
    return dict(target_m=target, episodes=episodes,
                note='Logged game observations, not proof of a global maximum. Trace decimal precision affects residuals.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path, help='measurements/runs/<run folder>')
    parser.add_argument('--target', type=int, default=130002, help='Default strictly exceeds previous 130001m witness')
    args = parser.parse_args()
    result = analyze(args.folder, args.target)
    (args.folder/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
