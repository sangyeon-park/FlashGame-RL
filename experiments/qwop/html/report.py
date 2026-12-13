"""Audited descriptive report for native QWOP from-scratch experiments."""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import re

from algorithms.off_policy import FastConfig, collect_events
from runtime.memory import read, write
from envs.qwop.html.env import is_better_qwop_evaluation


def timestamp(value):
    # Windows round-trip timestamps have seven fraction digits; Python3.10
    # accepts microseconds. Discard only the sub-microsecond seventh digit.
    return datetime.fromisoformat(re.sub(r'(\.\d{6})\d+',r'\1',value))


def summarize(path):
    m=read(path);group=Path(m['group']);out=Path(m['jobs'][0]['output'])
    result_path=out/'results.json'
    r=read(result_path if result_path.exists() else out/'status.json') if (result_path.exists() or (out/'status.json').exists()) else {}
    row=dict(manifest=str(path),output=str(out),algorithm=m['jobs'][0].get('algorithm','pqn' if 'pqn_config' in m else 'unknown'),state=r.get('state','pending'),
        global_step=r.get('global_step'),total_timesteps=r.get('total_timesteps'),
        main_elapsed_seconds=r.get('elapsed_seconds'),rollout_seconds=r.get('rollout_seconds'),update_seconds=r.get('update_seconds'),
        observed_training_clean_episodes=r.get('observed_clean_episodes'),best_eval=r.get('best_eval'),
        final_eval=r.get('final_eval'),latest_eval=r.get('latest_eval'),audit='pending')
    launch_path=group/'launch_status.json'
    if launch_path.exists():
        supervisor_state=read(launch_path)
        if supervisor_state.get('state')=='failed':
            row.update(state='failed',audit='failed_supervisor',last_learner_state=r.get('state'),
                supervisor_exit_code=supervisor_state.get('exit_code'))
            failure_path=group/'study_status.json'
            if failure_path.exists():row['failure']=read(failure_path).get('error')
            return row
    if r.get('state')!='completed':return row
    launch=read(group/'launch_status.json');entry=read(group/'scheduled_entry.json')
    if not (launch.get('state')=='completed' and launch.get('exit_code')==0 and entry.get('exit_code')==0 and entry.get('state')=='completed'):
        row['audit']='waiting_for_supervisor_exit';return row
    if not (out/'final.pt').is_file():raise RuntimeError('Completed run lacks final.pt')
    if 'fast_offpolicy_config' in m:
        c=FastConfig(**m['fast_offpolicy_config']);total=(c.total_timesteps+c.num_envs-1)//c.num_envs*c.num_envs
        if any(r.get(k)!=total for k in ['global_step','physical_frames','decision_steps','total_timesteps']):raise RuntimeError('Frame accounting mismatch')
        if r['updates']!=collect_events(0,total,c):raise RuntimeError('Update clock mismatch')
        pre=read(group/'preflight.json')
        if pre['initial_actor_sha256']!=r['initial_actor_sha256']:raise RuntimeError('Fresh initialization hash mismatch')
        final=read(group/'final_recheck.json');expected=row['final_eval']
        if any(final[k]!=expected[k] for k in ['frames','clear_rate','terminated','truncated']):raise RuntimeError('Final native replay mismatch')
        best=r.get('best_eval')
        if best is not None:
            check=read(group/'best_recheck.json')
            if not is_better_qwop_evaluation(check,None) or check['frames']!=best['frames']:raise RuntimeError('Best native replay mismatch')
            if check['checkpoint_sha256']!=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest():raise RuntimeError('Best checkpoint hash mismatch')
    else:
        if r['global_step']!=r['total_timesteps']:raise RuntimeError('PQN budget mismatch')
    row.update(audit='passed',final_sha256=hashlib.sha256((out/'final.pt').read_bytes()).hexdigest(),
        supervised_seconds=(timestamp(launch['at'])-timestamp(launch['started_at'])).total_seconds(),
        scheduled_seconds=(timestamp(entry['finished_at'])-timestamp(entry['started_at'])).total_seconds())
    log=out/'run_support/training_metrics.jsonl'
    if log.exists():
        import json
        tail=[json.loads(line) for line in log.read_text(encoding='utf8').splitlines()[-20:] if line.strip()]
        keys=set().union(*(x.get('losses',{}).keys() for x in tail)) if tail else set()
        row['tail_metric_mean']={k:sum(x['losses'][k] for x in tail if k in x.get('losses',{}))/sum(k in x.get('losses',{}) for x in tail) for k in keys}
    return row


def report(plan_path,extra=()):
    plan=read(plan_path);group=Path(plan['group'])
    rows=[summarize(Path(p)) for p in [plan['predecessor'],*plan['manifests'],*extra]]
    write(group/'audited_comparison.json',dict(runs=rows,deadline=plan['deadline'],
        qualification='One seed. Different frame budgets approximate equal wall time. Training episode counts are changing stochastic policies; evaluation is a single greedy fresh original-start native game, not browser RTA.'))
    lines=['| Run | State / audit | Physical frames | Supervised minutes | Best 100m seconds | Best native landing seconds | Final landing seconds |',
        '|---|---|---:|---:|---:|---:|---:|']
    def value(x):return '—' if x is None else f'{x:.2f}'
    for row in rows:
        best=row['best_eval'] or {};final=row['final_eval'] or {}
        lines.append(f"| {Path(row['output']).name} | {row['state']} / {row['audit']} | {row['global_step'] or 0:,} | {value(row.get('supervised_seconds')/60 if row.get('supervised_seconds') is not None else None)} | {value(best.get('time_100m_seconds'))} | {value(best.get('finish_time_seconds'))} | {value(final.get('finish_time_seconds'))} |")
    lines.extend(['','Times use frames/30Hz. Body-origin distance for the 100m field differs from native foot-contact jump/landing and score. A missing 100m field does not override native clean-landing flags.',
        '','Only completed runs with audit=passed are validated results. Best and final policies are distinct. No performance or algorithm-superiority conclusion follows from partial runs, one seed, or unequal physical frame budgets.'])
    (group/'audited_comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--extra-manifest',action='append',default=[])
    args=parser.parse_args();report(args.plan,args.extra_manifest)
