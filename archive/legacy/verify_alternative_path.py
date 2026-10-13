"""Paired injected-state replay with original engine physics; not a record attempt."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from search_survival_path import normalize_rotation

ROOT = Path(__file__).resolve().parent
LOG = ROOT/'measurements/runs/20260920_232532_182489/states.csv'
START = 178838
ALTERNATIVE = [0, -1, -1, -1, 0, 1, 1, 0, -1, 0]


def load_case():
    with LOG.open(encoding='utf-8', newline='') as source:
        rows = list(csv.DictReader(source))
    ix = next(i for i,r in enumerate(rows) if int(r['frame']) == START)
    tail = rows[ix:ix+10]
    assert len(tail)==10
    assert all(int(r['frame'])==START+i and r['episode']==tail[0]['episode'] for i,r in enumerate(tail))
    return rows[ix-1], tail


def predict(row, actions):
    b,v,o,q = [float(row[k]) for k in ('angle_before','velocity_before','outer_before','input_scale')]
    result=[]
    for i,a in enumerate(actions):
        alive = -110<=b<=80
        if not alive:
            result.append(dict(frame=START+i,going='no'))
            break
        v += a*q
        v += o*q/100
        b = normalize_rotation(b+v)
        o=b/3
        result.append(dict(frame=START+i,going='yes',angle=b,velocity=v))
        q+=.002
    return result


def build(continue_feedback=False, witness_actions=None):
    previous, rows = load_case()
    row=rows[0]
    cases={'control':[int(r['action']) for r in rows], 'alternative':ALTERNATIVE}
    if continue_feedback:cases={'continuation':ALTERNATIVE}
    if witness_actions is not None:
        if continue_feedback or not witness_actions or any(type(a)!=int or a not in (-1,0,1) for a in witness_actions):
            raise ValueError('Witness requires a nonempty fixed sequence of -1/0/1 actions')
        cases={'witness':witness_actions}
    controller=(ROOT/'feedback_beam.as').read_text(encoding='utf-8')
    controller='''autoWrap = function(angle) {
       angle = angle % 360;
       if(angle < -180) { angle += 360; }
       else if(angle > 180) { angle -= 360; }
       return angle;
    };
''' + controller.replace(
        'Math.abs(angle + (velocity + a * scale + outer * scale / 100) + 15)',
        'Math.abs(autoWrap(angle + (velocity + a * scale + outer * scale / 100)) + 15)'
    ).replace('var b = node.b + v;', 'var b = autoWrap(node.b + v);')
    cache=Path(os.environ.get('TEMP',tempfile.gettempdir()))/'walk-stork-ffdec'
    java=next(cache.glob('jre/**/bin/java.exe'),None)
    ffdec=cache/'ffdec.jar'
    if java is None or not ffdec.is_file():raise FileNotFoundError('FFDec/Java cache missing')
    products={}
    for label,actions in cases.items():
        encoded=len(actions)>1000 and not continue_feedback
        replay_init='      autoReplay = '+json.dumps(actions)+';'
        if encoded:replay_init=''
        expected=predict(row,actions)
        if label=='control':assert expected[-1]['going']=='no'
        else:assert len(expected)==len(actions) and all(x['going']=='yes' and -110<=x['angle']<=80 for x in expected)
        stop_condition='going == "no"' if continue_feedback else f'autoFrame >= {START+len(actions)-1} || going == "no"'
        injection=f'''
   if(!autoResumeLoaded) {{
      body._rotation = {float(row['angle_before'])!r};
      _rotation = {float(row['outer_before'])!r};
      bs = {float(row['velocity_before'])!r};
      bi = {float(row['input_scale'])-.002!r};
      _root.xx = {float(previous['distance_pixels'])!r};
      xs = {float(row['distance_pixels'])-float(previous['distance_pixels'])!r};
      autoFrame = {START-1};
{replay_init}
      autoResumeLoaded = true;
   }}
   if({stop_condition}) {{
      trace("STORK_TEST_DONE," + going + "," + autoFrame);
      return;
   }}
'''
        suffix=f'{label}_{len(actions)}' if witness_actions is not None else label
        swf=ROOT/'emulator'/f'bird_alternative_path_{suffix}.swf'
        with tempfile.TemporaryDirectory(prefix='stork-path-probe-') as tmp:
            for source in (ROOT/'autopilot_scripts').rglob('*.as'):
                text=source.read_text(encoding='utf-8')
                if 'enterFrame' in source.name:
                    text=text.replace('onClipEvent(enterFrame){','onClipEvent(enterFrame){'+injection,1)
                    start=text.index('      autoBestDistance =')
                    end=text.index('      if(autoAction == -1)',start)
                    choice=f'      autoAction = autoReplay[autoFrame - {START}];\n'
                    if encoded:
                        choice=f'      autoAction = autoReplay[Math.floor((autoFrame - {START}) / 1024)].charCodeAt((autoFrame - {START}) % 1024) - 49;\n'
                    if continue_feedback:
                        choice=f'''      if(autoFrame < {START+10}) {{
         autoAction = autoReplay[autoFrame - {START}];
      }} else {{
         autoAction = autoChoose(body._rotation, bs, _rotation, bi);
      }}
'''
                    text=text[:start]+choice+text[end:]
                elif '(load)' in source.name and continue_feedback:
                    end=text.rfind('}')
                    text=text[:end]+controller+'\n'+text[end:]
                elif '(load)' in source.name and encoded:
                    packed=''.join(str(x+1) for x in actions)
                    chunks=[packed[i:i+1024] for i in range(0,len(packed),1024)]
                    end=text.rfind('}')
                    text=text[:end]+'autoReplay = '+json.dumps(chunks)+';\n'+text[end:]
                target=Path(tmp)/source.relative_to(ROOT/'autopilot_scripts')
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_text(text,encoding='utf-8')
            subprocess.run([str(java),'-jar',str(ffdec),'-importScript',str(ROOT/'emulator/bird.swf'),str(swf),tmp],check=True)
        metadata=dict(policy=f'fixed {len(actions)}-frame {label} replay',
            resume_diagnostic=dict(source_log=str(LOG),frame=START,steps=len(actions),injected_state=row),
            run_kind='injected_state_diagnostic_NOT_distance_record',actions=actions,expected=expected,
            sha256=hashlib.sha256(swf.read_bytes()).hexdigest(),
            source_log_sha256=hashlib.sha256(LOG.read_bytes()).hexdigest(),
            qualification='Physics state injection, not full animation checkpoint or long-term survival')
        if continue_feedback:
            metadata.update(policy='verified 10-action prefix then unchanged wrap feedback beam 12/32',
                            feedback_start_frame=START+10,stop_condition='death_or_manual_close',
                            controller_sha256=hashlib.sha256(controller.encode()).hexdigest())
        swf.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        products[label]=(swf,metadata)
        print('Built only:',swf.name,'expected final:',expected[-1],flush=True)
    return products


def judge(folder, metadata, label):
    with (folder/'states.csv').open(encoding='utf-8',newline='') as source:
        rows=list(csv.DictReader(source))
    expected=metadata['expected']
    valid=len(rows)==len(expected)
    peak_error=0.
    for i,(row,pred) in enumerate(zip(rows,expected)):
        valid=valid and int(row['frame'])==pred['frame'] and int(row['action'])==metadata['actions'][i] and row['going']==pred['going']
        if pred['going']=='yes':
            angle=float(row['angle_after']);error=abs(angle-pred['angle'])
            peak_error=max(peak_error,error)
            valid=valid and error<0.01 and abs(float(row['velocity_after'])-pred['velocity'])<0.01
            if label=='alternative':valid=valid and -110<=angle<=80
    # Require the explicit completion marker, not just a partial CSV.
    valid=valid and 'STORK_TEST_DONE,' in (folder/'ruffle.log').read_text(encoding='utf-8')
    return dict(passed=bool(valid),rows=len(rows),peak_angle_error=peak_error,
                final=rows[-1] if rows else None)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--build-only',action='store_true')
    args=parser.parse_args()
    products=build()
    if args.build_only:return 0
    folder=ROOT/'measurements/alternative_path'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    result={'run_kind':'paired_injected_state_diagnostic_NOT_distance_record',
            'ruffle_sha256':hashlib.sha256((ROOT/'emulator/ruffle.exe').read_bytes()).hexdigest(),
            'cases':{},'long_term_survival_verified':False}
    for label,(swf,metadata) in products.items():
        print('\nCASE:',label,'-- Space to prepare, then Space again to start.',flush=True)
        subprocess.run([sys.executable,str(ROOT/'launch_logged_autopilot.py'),'--swf',str(swf),
                        '--log-dir',str(folder/label)],check=True)
        result['cases'][label]=judge(folder/label,metadata,label)
        print(label,result['cases'][label]['passed'],flush=True)
    result['verdict']='PASS_alternative_survives_original_death' if all(c['passed'] for c in result['cases'].values()) else 'NOT_CONFIRMED'
    (folder/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result['verdict'],'\nResult:',folder/'result.json')
    return 0 if result['verdict'].startswith('PASS') else 1


if __name__=='__main__':raise SystemExit(main())
