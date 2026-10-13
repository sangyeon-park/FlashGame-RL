"""One-off sequential protected studies; never resumes checkpoints.

Runs outside the Codex process tree through a scheduled task. A predecessor
must have verified artifacts AND a successful supervisor/entry exit before
any learner starts. Analysis is descriptive; follow-up choices belong to the
user-authorized campaign, not an unconditional retry loop.
"""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import time

import psutil


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path=Path(path);tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)


def verify(manifest):
    m=read(manifest);group=Path(m['group']);out=Path(m['jobs'][0]['output'])
    launch=read(group/'launch_status.json');entry=read(group/'scheduled_entry.json')
    result=read(out/'results.json')
    cfg=m.get('fast_offpolicy_config',m.get('pqn_config',{}))
    target=(math.ceil(cfg['total_timesteps']/cfg['num_envs'])*cfg['num_envs']
            if 'fast_offpolicy_config' in m else 29999104)
    if not (launch['state']=='completed' and launch['exit_code']==0
            and entry['state']=='completed' and entry['exit_code']==0
            and result['state']=='completed' and result['global_step']==target
            and (out/'final.pt').is_file()):
        raise RuntimeError(f'Completion audit failed: {manifest}')
    return result


def summary(manifest,result):
    m=read(manifest);out=Path(m['jobs'][0]['output']);support=out/'run_support'
    evaluations=[];metrics=[]
    for path,destination in [(support/'evaluations.jsonl',evaluations),(support/'training_metrics.jsonl',metrics)]:
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                if line.strip():destination.append(json.loads(line))
    best=result.get('best_eval');final=result.get('final_eval',result.get('latest_eval'))
    peak=max(evaluations,key=lambda e:e.get('distance_m',float('-inf')),default=final)
    tail=metrics[-20:]
    keys=set().union(*(row.get('losses',{}).keys() for row in tail)) if tail else set()
    means={k:sum(row['losses'][k] for row in tail if k in row.get('losses',{}))/sum(k in row.get('losses',{}) for row in tail) for k in keys}
    analysis=dict(manifest=str(manifest),initialization='from_scratch_only',
        global_step=result['global_step'],elapsed_seconds=result.get('elapsed_seconds'),
        rollout_seconds=result.get('rollout_seconds'),update_seconds=result.get('update_seconds'),
        best_eval=best,final_eval=final,peak_periodic_distance_evaluation=peak,
        evaluation_count=len(evaluations),observed_training_clean_episodes=result.get('observed_clean_episodes'),
        tail_metric_mean=means,qualification='Single seed, greedy fresh-original-start evaluation; different frame budgets match wall time, not sample efficiency.')
    write(Path(m['group'])/'queue_analysis.json',analysis)
    return analysis


def wait_predecessor(manifest, status):
    group=Path(read(manifest)['group'])
    missing_since=None
    while True:
        try:
            launch=read(group/'launch_status.json')
            pid=launch.get('launcher_pid');live=False
            if pid:
                try:
                    process=psutil.Process(pid)
                    live=process.is_running() and str(manifest).casefold() in ' '.join(process.cmdline()).casefold()
                except psutil.NoSuchProcess:pass
            if launch.get('state') in ('completed','failed'):
                # Entry may still be writing its terminal record.
                if launch.get('state')=='failed':raise RuntimeError('Predecessor failed; no automatic restart')
                try:return verify(manifest)
                except (FileNotFoundError,KeyError,RuntimeError):
                    if missing_since is None:missing_since=time.monotonic()
                    if time.monotonic()-missing_since>120:raise
            elif not live:
                if missing_since is None:missing_since=time.monotonic()
                if time.monotonic()-missing_since>120:raise RuntimeError('Predecessor supervisor missing without successful completion')
            else:missing_since=None
            write(status,dict(state='waiting_for_predecessor',predecessor=str(manifest),verified_live_pid=pid if live else None,at=datetime.now().astimezone().isoformat()))
        except (json.JSONDecodeError,PermissionError):pass
        time.sleep(10)


def run(plan_path):
    plan=read(plan_path);group=Path(plan['group']);status=group/'queue_status.json'
    completed=[]
    try:
        predecessor=Path(plan['predecessor'])
        result=wait_predecessor(predecessor,status)
        write(group/'predecessor_results.json',result)
        predecessor_best=result.get('best_eval')
        for manifest in plan['manifests']:
            if datetime.now().astimezone()>=datetime.fromisoformat(plan['deadline']):
                write(status,dict(state='deadline_reached',completed=completed));return 0
            m=read(manifest);source=Path(m['jobs'][0]['source_root'])
            write(status,dict(state='launching',active_manifest=manifest,completed=completed))
            command=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-WindowStyle','Hidden',
                '-File',str(source/'runtime/qwop_scheduled_entry.ps1'),'-Manifest',manifest,'-PythonExecutable',plan['python']]
            child=subprocess.Popen(command,cwd=source,creationflags=subprocess.CREATE_NO_WINDOW)
            while child.poll() is None:
                write(status,dict(state='running',active_manifest=manifest,entry_pid=child.pid,completed=completed,at=datetime.now().astimezone().isoformat()))
                time.sleep(10)
            if child.returncode!=0:raise RuntimeError(f'Study entry failed ({child.returncode}): {manifest}')
            result=verify(manifest);completed.append(summary(manifest,result))
            write(group/'comparison.json',dict(runs=completed,predecessor_best=predecessor_best))
        write(status,dict(state='completed',completed=completed,at=datetime.now().astimezone().isoformat()))
        return 0
    except BaseException as error:
        write(status,dict(state='failed',error=repr(error),completed=completed));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True)
    raise SystemExit(run(parser.parse_args().plan))
