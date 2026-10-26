"""Summarize the completed right study before the authorized fresh left launch."""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.pikachu.mastery import read,write,now
from experiments.pikachu.queue_followup import readiness


def validate_plan(plan):
    before=read(plan['right']['manifest']);after=read(plan['left']['manifest'])
    a,b=before['jobs'][0],after['jobs'][0]
    if (a['env_config']['learner_side']!='right' or a['config']['model']!='pikachu_right_court' or
            b['config']!=dict(a['config'],model='pikachu_left_court',seed=plan['left_seed']) or
            b['env_config']!=dict(a['env_config'],learner_side='left',eval_learner_side='left') or
            a['config']['seed']==b['config']['seed'] or
            before['mastery_settings']!=after['mastery_settings'] or before['goal']!=after['goal'] or
            before['evaluation_mode']!=after['evaluation_mode'] or not after['fresh_only'] or
            Path(after['baseline'])!=Path(a['output']) or
            a['output']==b['output'] or before['group']==after['group']):
        raise RuntimeError('Left successor must be fresh with only court/model/seed changes')
    for pointer,manifest in [(plan['right'],before),(plan['left'],after)]:
        if Path(pointer['group'])!=Path(manifest['group']) or Path(pointer['output'])!=Path(manifest['jobs'][0]['output']):
            raise RuntimeError('Plan pointer mismatch')
    return before,after


def completed_report(previous):
    from envs.pikachu_volleyball.mastery import full_sweep,VIDEO_ORDER
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    group=Path(previous['group']);output=Path(previous['jobs'][0]['output'])
    status=read(output/'status.json');certificate=read(output/'goal_certificate.json')
    side=previous['jobs'][0]['env_config']['learner_side']
    for value in (certificate['selection'],certificate['confirmation']):
        if not full_sweep(value,side=side):raise RuntimeError('Selection/confirmation certificate is not a full sweep')
    curriculum=status['environment_training']['evaluation_curriculum']
    if curriculum['passed_stages']!=list(VIDEO_ORDER):raise RuntimeError('Not all stage gates passed')
    audits={}
    for name in ('best','final'):
        value=read(output/(name+'_duckll260.json'))
        if not full_sweep(value['evaluation'],side=side):raise RuntimeError('Final audit is not a full sweep')
        audits[name]=dict(global_step=value['checkpoint_global_step'],
            sha256=hashlib.sha256((output/(name+'.pt')).read_bytes()).hexdigest(),
            **{k:value['evaluation'][k] for k in ('wins','losses','timeouts','matches')})
    ea=EventAccumulator(str(output/'tensorboard'));ea.Reload()
    events={e.step:e.wall_time for e in ea.Scalars('eval/passed_stages')}
    # File publication follows the elapsed sample by only its JSON write time.
    origin=(output/'status.json').stat().st_mtime-status['elapsed_seconds']
    stage_rows=[];step=0;stamp=origin
    for h in curriculum['history']:
        t=events[h['global_step']]
        stage_rows.append(dict(stage=h['passed'],timesteps=h['global_step']-step,
            seconds=t-stamp,cumulative_timesteps=h['global_step'],cumulative_seconds=t-origin))
        step=h['global_step'];stamp=t
    result=dict(side=side,seed=previous['jobs'][0]['config']['seed'],global_step=status['global_step'],
        elapsed_seconds=status['elapsed_seconds'],stages=stage_rows,audits=audits,
        confirmation_seed=certificate['confirmation_seed'],
        config=previous['jobs'][0]['config'],env_config=previous['jobs'][0]['env_config'],
        scope='Single fresh seed; stage intervals include rehearsal and evaluation. Times are approximate wall-clock seconds.')
    write(output/'result_summary.json',result)
    lines=[f'# CUDA DuckLL {side} seed{result["seed"]} result','',
        f'Timesteps: {result["global_step"]:,}; elapsed: {result["elapsed_seconds"]:.1f}s.',
        f'Selection260/260 plus confirmation260/260 (seed{result["confirmation_seed"]}); frozen best/final audits both260/260.',
        '', '| Stage | Timesteps in stage | Seconds | Cumulative timesteps | Cumulative seconds |',
        '|---|---:|---:|---:|---:|']
    for r in stage_rows:
        lines.append(f'| {r["stage"]} | {r["timesteps"]:,} | {r["seconds"]:.1f} | {r["cumulative_timesteps"]:,} | {r["cumulative_seconds"]:.1f} |')
    lines+=['',result['scope'],'','## Checkpoints','',json.dumps(audits,indent=2)]
    (output/'result_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


def transition(plan_path,*,launch_left=False):
    plan=read(plan_path);before,after=validate_plan(plan)
    state,reason=readiness(before)
    if state!='ready':return dict(state=state,reason=reason)
    report=completed_report(before)
    result=dict(state='summarized',report=str(Path(plan['right']['output'])/'result_summary.md'))
    if launch_left:
        group=Path(after['group'])
        if (group/'dispatch.json').exists():return dict(result,state='already_dispatched')
        # Never retry an uncertain dispatch, even if a process crashes before its PID is recorded.
        with (group/'handoff_launch_claim.json').open('x',encoding='utf-8') as stream:
            json.dump(dict(at=now(),plan=str(plan_path)),stream)
        from experiments.pikachu.launch import launch
        launch(group/'pointer.json')
        write(Path(before['project_root'])/'measurements/pikachu_cuda_mastery_run.json',plan['left'])
        write(group/'handoff_status.json',dict(state='launched',at=now(),right_report=result['report']))
        result['state']='launched'
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--launch-left',action='store_true');args=parser.parse_args()
    print(json.dumps(transition(args.plan,launch_left=args.launch_left),indent=2))
