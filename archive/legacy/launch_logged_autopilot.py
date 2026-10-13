"""Capture SWF trace output directly; no screen or keyboard control loop."""
import csv
import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

FIELDS = ['episode', 'frame', 'wall_ms', 'distance_m', 'distance_pixels',
          'angle_before', 'velocity_before', 'outer_before', 'input_scale',
          'action', 'angle_after', 'velocity_after', 'outer_after', 'going', 'fall']


def parse_row(line):
    marker = 'STORK_ROW,'
    if marker not in line:
        return None
    values = line.split(marker, 1)[1].strip().split(',')
    return values if len(values) == len(FIELDS) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--swf', default='emulator/bird_autopilot_logged.swf')
    parser.add_argument('--log-dir', type=Path)
    parser.add_argument('--ruffle-arg',action='append',default=[])
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    folder = args.log_dir or root / 'measurements' / 'runs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True, exist_ok=False)
    swf = root / args.swf
    metadata = json.loads(swf.with_suffix('.json').read_text(encoding='utf-8')) if swf.with_suffix('.json').exists() else {}
    (folder/'run.json').write_text(json.dumps({
        'swf': str(swf), 'sha256': hashlib.sha256(swf.read_bytes()).hexdigest(),
        'policy': metadata.get('policy', 'unspecified; identify by SWF hash'),
        'build_metadata': metadata,
        'time_note': 'wall_ms is wall time; frame counts physics updates; gate >=33ms',
    }, indent=2), encoding='utf-8')
    env = os.environ.copy()
    env['RUST_LOG'] = 'info,avm_trace=info'
    env['RUST_LOG_STYLE'] = 'never'
    print('Logs:', folder, flush=True)
    print('Press Space to prepare, wait for the start prompt, then press Space again.', flush=True)
    with (folder/'states.csv').open('w', newline='', encoding='utf-8') as output, \
         (folder/'ruffle.log').open('w', encoding='utf-8') as raw:
        writer = csv.writer(output)
        writer.writerow(FIELDS)
        output.flush()
        process = subprocess.Popen([str(root/'emulator/ruffle.exe'),*args.ruffle_arg,
            str(root/args.swf)], cwd=root, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', bufsize=1)
        try:
            for line in process.stdout:
                raw.write(line)
                raw.flush()
                if metadata.get('external_planner') and any(marker in line for marker in
                        ('STORK_NET_READY,','STORK_NET_ERROR,','STORK_NET_REJECT,')):
                    print(line[line.index('STORK_NET_'):].strip(),flush=True)
                if metadata.get('online_stable') and 'STORK_PLAN,' in line:
                    fields=line.split('STORK_PLAN,',1)[1].strip().split(',')
                    if len(fields)==4 and int(fields[0])%90==0:
                        print('planner frame=%s cost=%sms safe_depth=%s retained=%s' % tuple(fields),flush=True)
                if metadata.get('resume_diagnostic') and 'STORK_TEST_DONE,' in line:
                    print(line.split('STORK_TEST_DONE,',1)[1].strip(), flush=True)
                    print('Injected-state diagnostic finished; NOT a distance record.', flush=True)
                    process.terminate()
                    break
                row = parse_row(line)
                if row:
                    writer.writerow(row)
                    output.flush()
                    if int(row[1]) % 900 == 0 or row[13] == 'no':
                        print('frame=%s distance=%sm angle=%s status=%s' %
                              (row[1], row[3], row[10], row[13]), flush=True)
        except KeyboardInterrupt:
            process.terminate()
        finally:
            process.wait()
    print('Logs saved:', folder)


if __name__ == '__main__':
    main()
