"""Build/run a short real-engine rotation probe. Never a distance-record run."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import datetime

ROOT = Path(__file__).resolve().parent
DEFAULT_LOG = ROOT/'measurements/runs/20260920_221551_687647/states.csv'


def wrap(angle):
    angle = math.fmod(angle, 360.)
    return angle + 360 if angle < -180 else angle - 360 if angle > 180 else angle


def build(log, frame):
    with log.open(encoding='utf-8', newline='') as source:
        matches = [r for r in csv.DictReader(source) if int(r['frame']) == frame]
    if len(matches) != 1:
        raise ValueError('Expected exactly one matching logged frame')
    row = matches[0]
    b, v, outer, q = [float(row[k]) for k in
                      ('angle_before', 'velocity_before', 'outer_before', 'input_scale')]
    expected = []
    for action in (-1, 0, 1):
        nv = v + action*q
        nv += outer*q/100
        raw = b + nv
        expected.append(dict(action=action, raw=raw, wrapped=wrap(raw),
                             safe=-110 <= wrap(raw) <= 80))
    # Uses the original sprite's real _rotation setter/getter, not a fake object.
    # Restores the same recorded state separately for each action.
    code = '''onClipEvent(enterFrame){
       if(probeDone) { return; }
       probeDone = true;
       var probeAction;
       for(probeAction = -1; probeAction <= 1; probeAction++)
       {
          body._rotation = B;
          _rotation = O;
          bs = V;
          bi = Q;
          var probeBefore = body._rotation;
          var probeOuter = _rotation;
          if(probeAction == -1) { bs -= bi; }
          if(probeAction == 1) { bs += bi; }
          bs += _rotation * bi / 100;
          var probeRaw = body._rotation + bs;
          body._rotation += bs;
          _rotation = body._rotation / 3;
          body.head._rotation = -body._rotation;
          var probeAfter = body._rotation;
          var probeSafe = !(body._rotation < -110 || body._rotation > 80);
          trace("WRAP_PROBE," + probeAction + "," + probeBefore + "," +
                probeOuter + "," + probeRaw + "," + probeAfter + "," + bs + "," + probeSafe);
       }
       trace("WRAP_PROBE_DONE");
    }
    '''
    for key, value in [('B', b), ('O', outer), ('V', v), ('Q', q)]:
        code = code.replace('= '+key+';', '= '+repr(value)+';')
    cache = Path(os.environ.get('TEMP', tempfile.gettempdir()))/'walk-stork-ffdec'
    java = next(cache.glob('jre/**/bin/java.exe'), None)
    ffdec = cache/'ffdec.jar'
    if java is None or not ffdec.is_file():
        raise FileNotFoundError('Existing FFDec/Java cache not found')
    swf = ROOT/'emulator/bird_rotation_probe.swf'
    with tempfile.TemporaryDirectory(prefix='stork-wrap-build-') as temp:
        for source in (ROOT/'autopilot_scripts').rglob('*.as'):
            text = code if 'enterFrame' in source.name else source.read_text(encoding='utf-8')
            target = Path(temp)/source.relative_to(ROOT/'autopilot_scripts')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding='utf-8')
        subprocess.run([str(java), '-jar', str(ffdec), '-importScript',
                        str(ROOT/'emulator/bird.swf'), str(swf), temp], check=True)
    metadata = dict(source_log=str(log), source_frame=frame, logged_state=row,
                    expected=expected, swf_sha256=hashlib.sha256(swf.read_bytes()).hexdigest(),
                    qualification='Injected-state single-update engine probe; not natural gameplay or long-term survival')
    swf.with_suffix('.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return swf, metadata


def run(swf, metadata):
    folder = ROOT/'measurements/rotation_probe'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    metadata['ruffle_sha256'] = hashlib.sha256((ROOT/'emulator/ruffle.exe').read_bytes()).hexdigest()
    env = os.environ.copy()
    env['RUST_LOG'] = 'info,avm_trace=info'
    env['RUST_LOG_STYLE'] = 'never'
    print('Press Space to prepare, then Space again at the start prompt.')
    print('The diagnostic closes its own game window automatically. Logs:', folder, flush=True)
    process = subprocess.Popen([str(ROOT/'emulator/ruffle.exe'), str(swf)], cwd=ROOT,
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace', bufsize=1)
    observed = []
    complete = False
    try:
        with (folder/'ruffle.log').open('w', encoding='utf-8') as output:
            for line in process.stdout:
                output.write(line)
                output.flush()
                if 'WRAP_PROBE,' in line:
                    values = line.split('WRAP_PROBE,', 1)[1].strip().split(',')
                    if len(values) == 7:
                        a, before, outer, raw, after, velocity, safe = values
                        observed.append(dict(action=int(a), before=float(before), outer=float(outer),
                                             raw=float(raw), after=float(after), velocity=float(velocity),
                                             safe=safe == 'true'))
                        print(line.split('WRAP_PROBE,', 1)[1].strip(), flush=True)
                if 'WRAP_PROBE_DONE' in line:
                    complete = True
                    break
    except KeyboardInterrupt:
        print('Interrupted; this is not a passing result.')
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    passed = complete and len(observed) == 3
    if passed:
        for got, expected in zip(observed, metadata['expected']):
            passed = passed and got['action'] == expected['action'] and \
                abs(got['raw']-expected['raw']) < 1e-7 and \
                abs(got['after']-expected['wrapped']) < 1e-7 and got['safe'] == expected['safe']
    result = dict(metadata=metadata, observed=observed, complete=complete,
                  verdict='PASS_rotation_wrap_confirmed' if passed else 'NOT_CONFIRMED',
                  long_term_survival_verified=False)
    (folder/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result['verdict'], '\nResult:', folder/'result.json')
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', type=Path, default=DEFAULT_LOG)
    parser.add_argument('--frame', type=int, default=87369)
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    swf, metadata = build(args.log, args.frame)
    print('Model expectations:', json.dumps(metadata['expected'], indent=2))
    if args.build_only:
        print('Built only; no game launched:', swf)
        return 0
    return run(swf, metadata)


if __name__ == '__main__':
    raise SystemExit(main())
