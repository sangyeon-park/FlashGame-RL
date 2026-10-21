"""Execute an explicitly authorized finite list of fresh trials, sequentially."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
from runtime.memory import read,write

def validate_plan(plan):
    paths=[Path(x).resolve() for x in plan['manifests']]
    if not paths or len(paths)!=len(set(paths)):
        raise ValueError('Queue manifests must be nonempty and unique')
    outputs=set()
    for path in paths:
        m=read(path)
        if not m.get('fresh_only') or len(m.get('jobs',[]))!=1:
            raise ValueError('Only prepared single fresh trials are allowed')
        if bool(m.get('speed_study')) == bool(m.get('pqn_config')):
            raise ValueError('Select exactly one prepared PPO speed or PQN pipeline')
        j=m['jobs'][0]
        if m.get('pqn_config') and (m['pqn_config']!=j['config'] or j['config'].get('algorithm')!='pqn'):
            raise ValueError('Queued PQN configuration must match the pipeline')
        if any(k in m or k in j for k in ('resume','source_best','model_initialization')):
            raise ValueError('Queue cannot restore weights or optimizer')
        output=str(Path(j['output']).resolve())
        if output in outputs:raise ValueError('Duplicate trial output')
        outputs.add(output)
        if (Path(m['group'])/'launch_status.json').exists() or (Path(output)/'config.json').exists():
            raise ValueError('Refusing to rerun an already launched trial')
    return paths

def verify_completion(path,exit_code):
    m=read(path);o=Path(m['jobs'][0]['output']);l=read(Path(m['group'])/'launch_status.json')
    s=read(o/'status.json');pipeline=read(Path(m['group'])/'study_status.json');c=read(o/'config.json')
    if exit_code!=0 or l.get('exit_code')!=0 or s.get('state')!='completed' or pipeline.get('state')!='completed':
        raise RuntimeError('Trial did not complete normally; no next job will start')
    if not (o/'final.pt').is_file() or c.get('model_initialization',{}).get('kind')!='fresh':
        raise RuntimeError('Missing final checkpoint or fresh initialization evidence')
    if c['config']!=m['jobs'][0]['config'] or c['env_config']!=m['jobs'][0]['env_config']:
        raise RuntimeError('Saved configuration differs from the queued trial')
    batch=c['config']['num_envs']*c['config']['num_steps']
    expected=m['jobs'][0]['requested_total_timesteps']//batch*batch
    if s.get('global_step')!=expected:raise RuntimeError('Incomplete training budget')
    return {'output':str(o),'frames':s['global_step'],'best_fast':s.get('best_fast_eval'),
            'final_eval':s.get('latest_eval'),'initial_model_sha256':c.get('initial_model_sha256')}

def run(plan_path):
    plan_path=Path(plan_path).resolve();root=plan_path.parent;status=root/'queue_status.json'
    if status.exists():raise RuntimeError('Queue already started; no automatic resume')
    plan=read(plan_path);paths=validate_plan(plan);completed=[];child=None
    def publish(state,**extra):
        write(status,{'state':state,'queue_pid':os.getpid(),'at':datetime.now().astimezone().isoformat(),
                      'total_trials':len(paths),'completed':completed,**extra})
    publish('starting')
    try:
      for index,path in enumerate(paths):
        if (root/'STOP_QUEUE').exists():publish('cancelled',reason='STOP_QUEUE requested');return 1
        manifest=read(path);group=Path(manifest['group']);command=[sys.executable,'-u','-m','runtime.study','--manifest',str(path)]
        # Exclusive log creation protects all previous experiment outputs.
        with (group/'launcher.stdout.log').open('xb') as stdout,(group/'launcher.stderr.log').open('xb') as stderr:
            child=subprocess.Popen(command,cwd=plan['project_root'],stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            identity=psutil.Process(child.pid).create_time()
            write(group/'dispatch.json',{'pid':child.pid,'create_time':identity,'queue_pid':os.getpid(),
                                        'started_unix':time.time(),'command':command,'fresh_only':True})
            while child.poll() is None:
                publish('running',current_index=index+1,current_manifest=str(path),
                        current_output=manifest['jobs'][0]['output'],launcher_pid=child.pid,launcher_create_time=identity)
                if (root/'STOP_QUEUE').exists():
                    p=psutil.Process(child.pid)
                    if abs(p.create_time()-identity)>.01:raise RuntimeError('Launcher identity changed')
                    child.terminate();child.wait(timeout=30)
                    publish('cancelled',current_index=index+1,reason='STOP_QUEUE requested; owned launcher terminated')
                    return 1
                time.sleep(5)
            code=child.returncode;child=None
        result=verify_completion(path,code);completed.append({'index':index+1,'manifest':str(path),**result})
        publish('between_trials',next_index=index+2 if index+1<len(paths) else None)
      publish('completed');return 0
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate();child.wait(timeout=30)
        publish('failed',error=repr(error));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);a=p.parse_args()
    raise SystemExit(run(a.plan))
