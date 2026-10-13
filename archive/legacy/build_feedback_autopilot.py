"""Build only: never starts Ruffle. Keeps original physics and existing 33ms gate."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--java', type=Path)
    parser.add_argument('--ffdec', type=Path)
    parser.add_argument('--wrap-rotation', action='store_true')
    parser.add_argument('--resume-log', type=Path)
    parser.add_argument('--resume-frame', type=int, default=87369)
    parser.add_argument('--resume-steps', type=int, default=300)
    parser.add_argument('--stable-online', action='store_true')
    parser.add_argument('--external-planner', action='store_true')
    parser.add_argument('--resume-checkpoint',type=Path)
    parser.add_argument('--adaptive-recovery',action='store_true')
    args = parser.parse_args()
    if args.external_planner:args.stable_online=False;args.wrap_rotation=True
    if args.stable_online:args.wrap_rotation=True
    root = Path(__file__).resolve().parent
    cache = Path(os.environ.get('TEMP', tempfile.gettempdir()))/'walk-stork-ffdec'
    java = args.java or next(cache.glob('jre/**/bin/java.exe'), None)
    ffdec = args.ffdec or cache/'ffdec.jar'
    if java is None or not java.is_file() or not ffdec.is_file():
        parser.error('Provide --java PATH_TO_java.exe --ffdec PATH_TO_ffdec.jar')
    controller = (root/'feedback_beam.as').read_text(encoding='utf-8')
    if args.wrap_rotation and not args.stable_online:
        controller = '''autoWrap = function(angle) {
   angle = angle % 360;
   if(angle < -180) { angle += 360; }
   else if(angle > 180) { angle -= 360; }
   return angle;
};
''' + controller.replace(
            'Math.abs(angle + (velocity + a * scale + outer * scale / 100) + 15)',
            'Math.abs(autoWrap(angle + (velocity + a * scale + outer * scale / 100)) + 15)'
        ).replace('var b = node.b + v;', 'var b = autoWrap(node.b + v);')
    if args.stable_online:
        controller=(root/'feedback_stable_online.as').read_text(encoding='utf-8')
    if args.external_planner:
        controller=(root/'feedback_external.as').read_text(encoding='utf-8')
    resume = None
    injection = ''
    if args.resume_checkpoint:
        if args.resume_log or not args.external_planner or args.resume_steps<1:
            parser.error('Checkpoint requires external planner, positive steps, and no resume-log')
        checkpoint=json.loads(args.resume_checkpoint.read_text(encoding='utf-8'))
        b,v,o,q=checkpoint['state_before'];frame=checkpoint['frame']
        if not (-110<=b<=80 and 0<q<1e6 and abs(v)<1e12 and abs(o)<=180 and frame>0):
            parser.error('Invalid checkpoint state')
        resume=dict(source_checkpoint=str(args.resume_checkpoint.resolve()),frame=frame,
                    steps=args.resume_steps,checkpoint=checkpoint)
        injection=f'''
   if(!autoResumeLoaded) {{
      body._rotation = {b!r};
      _rotation = {o!r};
      bs = {v!r};
      bi = {q-.002!r};
      _root.xx = {checkpoint['distance_pixels_before']!r};
      xs = {checkpoint['xs_before']!r};
      autoFrame = {frame-1};
      autoResumeLoaded = true;
   }}
   if(autoFrame >= {frame-1+args.resume_steps} || going == "no") {{
      trace("STORK_TEST_DONE," + going + "," + autoFrame);
      return;
   }}
'''
    if args.resume_log:
        if not args.wrap_rotation or args.resume_steps < 1:
            parser.error('Resume diagnostic requires --wrap-rotation and positive --resume-steps')
        with args.resume_log.open(encoding='utf-8', newline='') as source:
            rows = list(csv.DictReader(source))
        matches = [i for i,r in enumerate(rows) if int(r['frame']) == args.resume_frame]
        if len(matches)!=1 or matches[0]==0:
            parser.error('Need a unique frame with preceding row')
        row, prev = rows[matches[0]], rows[matches[0]-1]
        if row['episode']!=prev['episode'] or int(prev['frame'])!=args.resume_frame-1:
            parser.error('Resume predecessor mismatch')
        resume = dict(source_log=str(args.resume_log.resolve()), frame=args.resume_frame,
                      steps=args.resume_steps, injected_state=row)
        injection = f'''
   if(!autoResumeLoaded) {{
      body._rotation = {float(row['angle_before'])!r};
      _rotation = {float(row['outer_before'])!r};
      bs = {float(row['velocity_before'])!r};
      bi = {float(row['input_scale'])-.002!r};
      _root.xx = {float(prev['distance_pixels'])!r};
      xs = {float(row['distance_pixels'])-float(prev['distance_pixels'])!r};
      autoFrame = {args.resume_frame-1};
      autoResumeLoaded = true;
   }}
   if(autoFrame >= {args.resume_frame-1+args.resume_steps} || going == "no") {{
      trace("STORK_TEST_DONE," + going + "," + autoFrame);
      return;
   }}
'''
    name = 'bird_online_stable_h256_w64' if args.stable_online else 'bird_feedback_beam'
    if args.external_planner:name='bird_external_planner'
    if args.wrap_rotation:name += '_wrap'
    if resume:name += '_resume'
    swf = root/'emulator'/f'{name}.swf'
    with tempfile.TemporaryDirectory(prefix='stork-feedback-build-') as tmp:
        for source in (root/'autopilot_scripts').rglob('*.as'):
            text = source.read_text(encoding='utf-8')
            if 'enterFrame' in source.name:
                if injection:
                    text = text.replace('onClipEvent(enterFrame){', 'onClipEvent(enterFrame){'+injection, 1)
                start = text.index('      autoBestDistance =')
                end = text.index('      if(autoAction == -1)', start)
                text = text[:start] + '      autoAction = autoChoose(body._rotation, bs, _rotation, bi);\n' + text[end:]
                if args.external_planner:
                    text=text.replace('   autoLastTick = getTimer();',
                        '   autoLastTick = getTimer();\n   if(!netBeforeStep()) { return; }')
                    text=text.replace('autoAction = autoChoose(body._rotation, bs, _rotation, bi);','autoAction = netAction;')
                if args.stable_online:
                    text=text.replace('      autoAction = autoChoose(body._rotation, bs, _rotation, bi);',
                        '''      autoPlanStarted = getTimer();
      autoAction = autoChoose(body._rotation, bs, _rotation, bi);
      if(autoFrame % 30 == 0) {
         trace("STORK_PLAN," + autoFrame + "," + (getTimer() - autoPlanStarted) + "," + autoPlanDepth + "," + autoRetained);
      }''')
            elif '(load)' in source.name:
                end = text.rfind('}')
                text = text[:end] + controller + '\n' + text[end:]
            target = Path(tmp)/source.relative_to(root/'autopilot_scripts')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding='utf-8')
        subprocess.run([str(java), '-jar', str(ffdec), '-importScript',
                        str(root/'emulator/bird.swf'), str(swf), tmp], check=True)
    swf.with_suffix('.json').write_text(json.dumps({
        'policy': ('external Python MPC h256; w384/cell1e-7 at every lead-aware 360-q boundary after q719.926, otherwise w64; async lead12/buffer64; drain safe buffer before native game over' if args.adaptive_recovery else 'external Python MPC h256/w64; async lead12/buffer64; per-update state guard') if args.external_planner else 'online stable-curve MPC; horizon=256 width=64; revalidated previous plan; no stored actions' if args.stable_online else 'feedback beam; horizon=12, width=32; rank minimum margin then quadratic state cost',
        'external_planner':args.external_planner,
        'external_protocol':'int26_v1' if args.external_planner else None,
        'adaptive_recovery':args.adaptive_recovery,
        'online_stable':args.stable_online,
        'wrap_rotation': args.wrap_rotation,
        'resume_diagnostic': resume,
        'run_kind': 'injected_state_diagnostic_NOT_distance_record' if resume else 'from_start_gameplay',
        'sha256': hashlib.sha256(swf.read_bytes()).hexdigest(),
        'original_sha256': hashlib.sha256((root/'emulator/bird.swf').read_bytes()).hexdigest(),
        'controller_sha256': hashlib.sha256(controller.encode()).hexdigest(),
        'physics': 'original update equations; existing >=33ms update gate retained',
        'qualification': 'experimental feedback policy; offline witness is NOT a performance guarantee',
    }, indent=2), encoding='utf-8')
    print('Built (not launched):', swf)


if __name__ == '__main__':
    main()
