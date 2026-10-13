"""Frozen sequential QWOP PPO ablations, memory gates and four-run comparison."""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime,timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import psutil

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
GUARD=dict(pause_commit=.85,resume_commit=.75,pause_ram_gib=4.,resume_ram_gib=6.,
           pause_processes=1000,resume_processes=700,poll_seconds=5)


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf8'))
    except (OSError,ValueError):return {}


def write(path,value,optional=False):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    try:
        tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
        for attempt in range(12):
            try:tmp.replace(path);return
            except PermissionError:
                if attempt==11:raise
                time.sleep(min(.01*2**attempt,.25))
    except OSError as error:
        if not optional:raise
        print(f'Optional telemetry write failed: {path}: {error}',file=sys.stderr,flush=True)


def sample(pid=None):
    memory=psutil.virtual_memory()
    commit=commit_limit=commit_used=None
    if os.name=='nt':
        class Status(ctypes.Structure):
            _fields_=[('length',wintypes.DWORD),('load',wintypes.DWORD)]+[
                (n,ctypes.c_ulonglong) for n in ('total_physical','available_physical',
                    'total_commit','available_commit','total_virtual','available_virtual','extra')]
        for _ in range(3):
            status=Status();status.length=ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                commit=1-status.available_commit/status.total_commit
                commit_limit=status.total_commit/2**30
                commit_used=(status.total_commit-status.available_commit)/2**30
                break
            time.sleep(.05)
    result=dict(at=datetime.now().astimezone().isoformat(),commit_fraction=commit,
                commit_limit_gib=commit_limit,commit_used_gib=commit_used,
                available_ram_gib=memory.available/2**30,process_count=len(psutil.pids()))
    if pid is not None:
        if pressured(result):
            result.update(owned_private_gib=None,owned_process_count=None,
                          owned_metrics_skipped='system pressure; avoid process tree enumeration')
            return result
        try:
            parent=psutil.Process(pid);tree=[parent,*parent.children(recursive=True)]
        except (psutil.NoSuchProcess,psutil.AccessDenied):tree=[]
        private=0
        for process in tree:
            try:
                info=process.memory_info();private+=getattr(info,'private',info.rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        result.update(owned_private_gib=private/2**30,owned_process_count=len(tree))
    return result


def pressured(value):
    return ((value['commit_fraction'] is not None and value['commit_fraction']>=GUARD['pause_commit'])
            or value['available_ram_gib']<GUARD['pause_ram_gib']
            or value['process_count']>=GUARD['pause_processes'])


def recovered(value):
    return ((value['commit_fraction'] is None or value['commit_fraction']<GUARD['resume_commit'])
            and value['available_ram_gib']>=GUARD['resume_ram_gib']
            and value['process_count']<GUARD['resume_processes'])


class MemoryGate:
    def __init__(self,path,capture_diagnostics=True):
        self.path=Path(path);self.next_check=0;self.capture_diagnostics=capture_diagnostics
        self._captured_incident=False
    def _capture_pressure(self):
        if not self.capture_diagnostics or self._captured_incident:return
        self._captured_incident=True
        def capture():
            try:
                from .resource_audit import process_snapshot
                snapshot=process_snapshot(max_seconds=.5,max_rows=5000)
                # Do not block the dispatch gate on process metadata retrieval.
                stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                write(self.path.parent/f'pressure_processes_{stamp}.json',snapshot,optional=True)
            except Exception as error:
                print(f'Optional pressure snapshot failed: {error}',file=sys.stderr,flush=True)
        threading.Thread(target=capture,daemon=True,name='pressure-process-snapshot').start()
    def wait(self):
        if time.monotonic()<self.next_check:return
        # The pause decision must not enumerate process trees. Under a process
        # storm children(recursive=True) can stall before protection is applied.
        value=sample()
        if pressured(value):
            while not recovered(value):
                write(self.path,dict(state='paused_for_memory',**value),optional=True)
                self._capture_pressure()
                try:
                    with self.path.with_suffix('.history.jsonl').open('a',encoding='utf8') as history:
                        history.write(json.dumps(dict(state='paused_for_memory',**value))+'\n')
                except OSError as error:
                    print(f'Optional memory history failed: {error}',file=sys.stderr,flush=True)
                time.sleep(GUARD['poll_seconds']);value=sample()
            self._captured_incident=False
        write(self.path,dict(state='running',**value),optional=True)
        # Telemetry polls at 5s; the dispatch gate checks cheaply every second.
        self.next_check=time.monotonic()+1.


def prepare():
    stamp=datetime.now()
    group=PROJECT/'measurements'/f'qwop_ppo_ablation_{stamp:%Y%m%d_%H%M%S}'
    group.mkdir(parents=True,exist_ok=False)
    baseline=ROOT/'results/qwop/ppo_20261008_182107'
    original=read(baseline/'config.json')
    if not original or not (baseline/'best.pt').exists():raise RuntimeError('Missing original PPO reference')
    base_config=original['config']
    common_env=dict(original['env_config'],qwop_backend='chrome',qwop_worker_mode='process',qwop_workers=6)
    jobs=[]
    for index,(key,gamma,physical_rollout,repeat) in enumerate([
        ('gamma_long',.999,128,1),('repeat2',.99,32,2),('both',.999,128,2)]):
        output=ROOT/'results/qwop'/f"ppo_{stamp+timedelta(seconds=index):%Y%m%d_%H%M%S}_{key}"
        support=output/'run_support';source=support/'source'
        support.mkdir(parents=True,exist_ok=False);(source/'RL').mkdir(parents=True)
        paths=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.py','.js','.cjs','.json','.md','.txt')]
        for path in paths:shutil.copy2(path,source/'RL'/path.name)
        shutil.copytree(ROOT/'assets/qwop',source/'RL/assets/qwop')
        hashes={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in source.rglob('*') if p.is_file()}
        config=dict(base_config,gamma=gamma,num_steps=physical_rollout//repeat)
        env=dict(common_env,qwop_action_repeat=repeat,qwop_repeat_discount=gamma if repeat>1 else 1.)
        job=dict(key=key,algorithm='ppo',config=config,env_config=env,physical_rollout=physical_rollout,
                 requested_total_timesteps=30_000_000,output=str(output),source_root=str(source),
                 device='cpu',state='queued',baseline_episodes=100,source_sha256=hashes)
        jobs.append(job);write(support/'experiment.json',job)
    manifest=dict(created_at=stamp.astimezone().isoformat(),group=str(group),baseline=str(baseline),
        baseline_best_sha256=hashlib.sha256((baseline/'best.pt').read_bytes()).hexdigest(),
        baseline_physical_frames=read(baseline/'results.json')['global_step'],
        timestep_unit='frames',requested_frames=30_000_000,effective_target_frames=29_999_104,
        evaluation_frame_interval=409600,plasticity_frame_interval=40960,guard=GUARD,jobs=jobs,
        comparison_scope='Original completed run plus three fresh seed-1 runs; no warmstart. One seed per condition. Times are nominal frame/30Hz; original run used serial Chrome, new runs use six processes. Runtime comparisons include this backend difference.')
    write(group/'manifest.json',manifest)
    print(group/'manifest.json',flush=True)
    return group/'manifest.json'


def objects(job):
    from .config import EnvConfig,PPOConfig
    config,env=PPOConfig(**job['config']),EnvConfig(**job['env_config'])
    env.validate_training_objective(config)
    return config,env


def preview(manifest):
    import torch
    from .ppo_agent import PPOAgent
    from .training_summary import model_diagram
    torch.set_num_threads(1)
    for job in manifest['jobs']:
        config,env=objects(job);config.validate();env.validate()
        agent=PPOAgent(config,'cpu');diagram=model_diagram(agent.model,env)
        row=dict(config=config.to_dict(),env_config=env.to_dict(),diagram=diagram,
            parameter_count=sum(p.numel() for p in agent.model.parameters()),
            rollout_decisions=config.num_steps,rollout_frames=job['physical_rollout'],
            batch_decisions=config.batch_size,minibatch_decisions=config.batch_size//config.num_minibatches,
            batch_size_is_upper_bound=config.complete_episode_rollout,
            evaluation_frame_interval=manifest['evaluation_frame_interval'])
        write(Path(job['output'])/'run_support/resolved_config.json',row)
        print(job['key']+'\n'+diagram+'\n'+json.dumps(row,ensure_ascii=False,indent=2),flush=True)


def preflight(manifest):
    import numpy as np
    import torch
    from .ppo_agent import PPOAgent
    from .qwop import VectorQWOPEnv
    torch.set_num_threads(1);reports=[]
    probe_updates=manifest.get('preflight_updates',32)
    if not isinstance(probe_updates,int) or not 1<=probe_updates<=32:
        raise ValueError('Preflight updates must be an integer from1 to32')
    for job in manifest['jobs']:
        if pressured(sample()):
            raise RuntimeError('Memory pressure during preflight; full runs not started')
        start=time.perf_counter();torch.manual_seed(1);np.random.seed(1)
        config,env_config=objects(job)
        agent=PPOAgent(config,'cpu')
        if job.get('model_initialization'):
            from .qwop_transfer import initialize_model
            initialize_model(agent,job['model_initialization'])
        env=VectorQWOPEnv(config.num_envs,env_config,'cpu')
        report=dict(key=job['key'],config=job['config'],buffer_mib=sum(v.numel()*v.element_size()
            for v in vars(agent).values() if isinstance(v,torch.Tensor))/2**20,samples=[])
        probe_episodes=probe_clean_landings=0
        preflight_gate=MemoryGate(Path(job['output'])/'run_support/preflight_memory_gate.json')
        try:
            obs=env.reset();physical=0;peak=sample(os.getpid())
            if pressured(peak):
                raise RuntimeError('Memory pressure during preflight; full runs not started')
            # Exercise peak initialization of training + 100-world random baseline.
            baseline_env=VectorQWOPEnv(100,env_config,'cpu')
            try:report['baseline_initialization_memory']=sample(os.getpid())
            finally:baseline_env.close()
            if pressured(report['baseline_initialization_memory']):
                raise RuntimeError('Memory pressure during preflight; full runs not started')
            probe_start=time.perf_counter()
            for iteration in range(probe_updates):
                if pressured(sample(os.getpid())):
                    raise RuntimeError('Memory pressure during preflight; full runs not started')
                if config.complete_episode_rollout:
                    from .ppo_complete_episodes import collect_complete_episodes
                    batch=collect_complete_episodes(agent,env,env_config,before_step=preflight_gate.wait)
                    obs=batch.next_obs
                    physical+=batch.physical_frames
                    probe_episodes+=int(batch.episode_batch[...,0].sum())
                    probe_clean_landings+=int(batch.episode_batch[...,1].sum())
                for step in range(0 if config.complete_episode_rollout else config.num_steps):
                    outcome=env.step(agent.act(step,obs))
                    probe_done=outcome.terminated|outcome.truncated
                    probe_episodes+=int(probe_done.sum())
                    probe_clean_landings+=int((probe_done & outcome.episode_success).sum())
                    agent.record_outcomes(step,outcome.rewards,env_config.learning_terminated(outcome.terminated,outcome.truncated),outcome.truncated,
                                          outcome.final_obs,outcome.transition_frames)
                    physical+=int(outcome.transition_frames.sum()) if outcome.transition_frames is not None else config.num_envs
                    obs=outcome.obs
                targets=agent.compute_returns(obs)
                if not all(torch.isfinite(t).all() for t in targets):raise RuntimeError('Nonfinite return targets')
                if manifest.get('gradient_diagnostics') and iteration==0:
                    from .ppo_diagnostics import loss_interference
                    report['loss_interference']=loss_interference(agent,targets)
                agent.learn(targets)
                if not all(torch.isfinite(p).all() for p in agent.model.parameters()):raise RuntimeError('Nonfinite parameters')
                memory=sample(os.getpid())
                if pressured(memory):
                    raise RuntimeError('Memory pressure during preflight; full runs not started')
                if memory['owned_private_gib']>peak['owned_private_gib']:peak=memory
                report['samples'].append(dict(iteration=iteration+1,physical_frames=physical,
                    episodes=probe_episodes,clean_landings=probe_clean_landings,
                    **agent.last_learning_metrics,memory=memory))
            report.update(state='passed',physical_frames=physical,elapsed_seconds=time.perf_counter()-start,
                          episodes=probe_episodes,clean_landings=probe_clean_landings,
                          training_probe_seconds=time.perf_counter()-probe_start,
                          peak_training_memory=peak,max_grad_norm=max(r['grad_norm_max'] for r in report['samples']),
                          max_value_loss=max(r['value_loss'] for r in report['samples']),
                          max_approx_kl=max(r['approx_kl'] for r in report['samples']),
                          minimum_entropy=min(r['policy_entropy'] for r in report['samples']))
        except BaseException as error:
            report.update(state='failed',error=repr(error));reports.append(report)
            write(Path(manifest['group'])/'preflight.json',dict(state='failed',reports=reports))
            raise
        finally:env.close()
        reports.append(report);print(json.dumps({k:v for k,v in report.items() if k not in ('samples','config')},ensure_ascii=False),flush=True)
        write(Path(manifest['group'])/'preflight.json',dict(state='passed' if len(reports)==len(manifest['jobs']) else 'running',reports=reports))


def worker(manifest,index):
    import torch
    from .qwop_chrome_runtime import ChromeRuntime
    from .qwop_multiprocess import VectorProcessQWOPEnv
    from .train_pqn import train
    job=manifest['jobs'][index];config,env=objects(job)
    torch.set_num_threads(1)
    gate=MemoryGate(Path(job['output'])/'run_support/memory_gate.json')
    original_eval=ChromeRuntime.eval;original_dispatch=VectorProcessQWOPEnv._dispatch
    def guarded_eval(runtime,code):gate.wait();return original_eval(runtime,code)
    def guarded_dispatch(runtime,command):gate.wait();return original_dispatch(runtime,command)
    ChromeRuntime.eval=guarded_eval;VectorProcessQWOPEnv._dispatch=guarded_dispatch
    try:
        result=train(config,env,job['requested_total_timesteps'],Path(job['output']),'training','cpu',
            baseline_episodes=job['baseline_episodes'],timestep_unit='frames',prepared_output=True,
            evaluation_frame_interval=manifest['evaluation_frame_interval'],
            plasticity_frame_interval=manifest['plasticity_frame_interval'],
            model_initialization=job.get('model_initialization'))
    finally:ChromeRuntime.eval=original_eval;VectorProcessQWOPEnv._dispatch=original_dispatch
    print(f"Completed {job['key']} at {result['physical_frames']} physical frames",flush=True)


def comparison(manifest):
    import torch
    from statistics import median
    from .config import EnvConfig
    from .model import build_model
    from .qwop import evaluate_qwop
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    torch.set_num_threads(1);rows=[]
    entries=[dict(key='original',output=manifest['baseline'])]+manifest.get('reference_runs',[])+manifest['jobs']
    for job in entries:
        output=Path(job['output']);result=read(output/'results.json')
        path=output/'best.pt';metrics=None;common_metrics=None
        if path.exists():
            checkpoint=torch.load(path,map_location='cpu',weights_only=False)
            model=build_model(checkpoint['config']);model.load_state_dict(checkpoint['model_state_dict'])
            model.eval();env=EnvConfig(**checkpoint['env_config'])
            metrics=evaluate_qwop(model,env)
            if manifest.get('common_objective_env'):
                common_env=EnvConfig(**manifest['common_objective_env'])
                common_metrics=(metrics if env.to_dict()==common_env.to_dict() else
                                evaluate_qwop(model,common_env))
        events=EventAccumulator(str(output/'tensorboard'),size_guidance={'scalars':0}).Reload()
        evaluations=events.Scalars('eval/clear_rate') if 'eval/clear_rate' in events.Tags().get('scalars',[]) else []
        diagnostics={}
        for tag in ('train/value_loss','train/explained_variance','train/approx_kl',
                    'train/clip_fraction','train/policy_entropy','train/recent_clear_rate',
                    'train/rollout_terminal_coverage'):
            values=events.Scalars(tag) if tag in events.Tags().get('scalars',[]) else []
            late=[e.value for e in values if e.step>=20_000_000 and math.isfinite(e.value)]
            diagnostics[tag]=dict(count=len(values),last=values[-1].value if values else None,
                late_median=median(late) if late else None,
                nonfinite_count=sum(not math.isfinite(e.value) for e in values))
        rows.append(dict(key=job['key'],output=str(output),physical_frames=result.get('physical_frames',result.get('global_step')),
            decision_steps=result.get('decision_steps',result.get('global_step')),
            elapsed_seconds=result.get('elapsed_seconds'),best_saved=result.get('best_eval'),best_reevaluation=metrics,
            common_objective_evaluation=common_metrics,
            final_evaluation=result.get('final_eval'),recent_clear_rate=result.get('recent_clear_rate'),
            initial_evaluation=read(output/'initial_evaluation.json') or None,
            model_initialization=read(output/'config.json').get('model_initialization',dict(kind='fresh')),
            evaluation_count=len(evaluations),
            clean_evaluation_count=sum(e.value==1. for e in evaluations),
            first_clean_evaluation_step=next((e.step for e in evaluations if e.value==1.),None),
            training_diagnostics=diagnostics,
            best_sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None))
    assert rows[0]['best_sha256']==manifest['baseline_best_sha256'],'Original model changed during study'
    report=dict(scope=manifest['comparison_scope'],runs=rows)
    write(Path(manifest['group'])/'comparison.json',report)
    lines=[f'QWOP PPO {len(entries)}조건 비교','',manifest['comparison_scope'],'',
           '| 조건 | 물리 프레임 | 행동 결정 | 최고 100m 시간 | 최고 정상 착지 시간 | 학습 시간 |',
           '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        metrics=row['best_reevaluation'] or {}
        fmt=lambda key:f"{metrics[key]:.3f}s" if metrics.get(key) is not None else '정상 완주 모델 없음'
        lines.append(f"| {row['key']} | {row['physical_frames']:,} | {row['decision_steps']:,} | {fmt('time_100m_seconds')} | {fmt('finish_time_seconds')} | {row['elapsed_seconds']/3600:.2f}h |")
    lines+=['','각 조건 seed=1의 한 실행이다. 단일 결정적 평가는 반복 실험의 성공률 추정이 아니다.',
            '시간은 게임 프레임/30Hz이며 원본 브라우저 RTA 기록과 구별한다. best는 정상 착지 종료 시간이 가장 짧은 모델이다.']
    (Path(manifest['group'])/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    if manifest.get('common_objective_env'):
        current=rows[-1];new=current['best_reevaluation'] or {}
        differences=[]
        for reference in rows[:-1]:
            previous=reference['best_reevaluation'] or {}
            a,b=previous.get('finish_time_seconds'),new.get('finish_time_seconds')
            differences.append(dict(reference=reference['key'],
                landing_seconds_change=None if a is None or b is None else b-a,
                landing_time_reduction_percent=None if a is None or b is None else 100*(a-b)/a))
        analysis=dict(state='completed',new_condition=current['key'],comparisons=differences,
            best=current['best_reevaluation'],final=current['final_evaluation'],
            initial=current['initial_evaluation'],model_initialization=current['model_initialization'],
            common_objective_returns={r['key']:(r['common_objective_evaluation'] or {}).get('ep_return') for r in rows},
            training_diagnostics=current['training_diagnostics'],
            clean_evaluation_count=current['clean_evaluation_count'],evaluation_count=current['evaluation_count'],
            qualification=manifest['comparison_scope']+' GAE, clipped PPO and entropy regularization are approximate optimization, not a guarantee of finding a faster policy. Compare times and the common finite objective, not raw returns or value losses from different reward definitions.')
        write(Path(manifest['group'])/'analysis.json',analysis)
        text_lines=['완주 시간 목적 정렬 PPO 실험 분석','',
            '기본 수익: 정상 착지 1−T/250, 모든 실패 −1. gamma=1. 거리 potential은 종료까지 합치면 초기 상태 상수만 남는다.',
            manifest['comparison_scope'],
            f"초기화 방식: {json.dumps(current['model_initialization'],ensure_ascii=False)}",'']
        for difference in differences:
            change=difference['landing_seconds_change'];percent=difference['landing_time_reduction_percent']
            text_lines.append(f"{difference['reference']} 대비: 정상 완주 모델 없음" if change is None else
                f"{difference['reference']} 대비 착지 시간 변화 {change:+.3f}초, 시간 단축률 {percent:+.2f}%")
        text_lines+=['',f"정상 완주 평가 checkpoint 수: {current['clean_evaluation_count']}/{current['evaluation_count']}. 각 평가 1회이며 반복 성공률 추정이 아니다.",
            f"학습 전 전이 정책 평가: {json.dumps(current['initial_evaluation'],ensure_ascii=False)}",
            f"최종 모델 평가: {json.dumps(current['final_evaluation'],ensure_ascii=False)}",'',
            '기한을 포함한 전체 episode return은 목표와 정렬됐다. 다만 seed 1의 한 번의 실행이므로 일반적인 개선 효과와 reward/gamma의 개별 기여는 입증하지 못한다.',
            'critic 설명분산·정책 KL·최근 완주율의 후반 중앙값과 마지막 값은 analysis.json을 확인한다. 보상 스케일이 다르므로 value_loss 원시 크기로 우열을 판단하지 않는다.']
        (Path(manifest['group'])/'analysis.md').write_text('\n'.join(text_lines)+'\n',encoding='utf8')
    return report


def supervisor(manifest,manifest_path):
    group=Path(manifest['group']);jobs=[dict(j) for j in manifest['jobs']]
    if read(group/'preflight.json').get('state')!='passed':raise RuntimeError('Preflight has not passed')
    state=dict(state='running',supervisor_pid=os.getpid(),jobs=jobs,started_at=datetime.now().astimezone().isoformat())
    write(group/'study_status.json',state)
    for index,job in enumerate(jobs):
        while pressured(sample()):
            state.update(state='waiting_for_memory',active_job=job['key']);write(group/'study_status.json',state,optional=True)
            time.sleep(GUARD['poll_seconds'])
        support=Path(job['output'])/'run_support'
        with (support/'stdout.log').open('wb') as out,(support/'stderr.log').open('wb') as err:
            child=subprocess.Popen([sys.executable,'-u','-m','RL.qwop_ablation','--manifest',str(manifest_path),
                '--worker',str(index)],cwd=job['source_root'],stdout=out,stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            job.update(state='running',pid=child.pid,started_at=datetime.now().astimezone().isoformat())
            while child.poll() is None:
                progress=read(Path(job['output'])/'status.json');resource=sample(child.pid)
                gate=read(support/'memory_gate.json')
                job.update(state=gate.get('state','running'),global_step=progress.get('global_step',0),
                           best_eval=progress.get('best_eval'))
                state.update(state=job['state'],active_job=job['key'],sample=resource)
                write(group/'study_status.json',state,optional=True)
                try:
                    with (support/'resources.jsonl').open('a',encoding='utf8') as log:log.write(json.dumps(resource)+'\n')
                except OSError as error:print(f'Optional resource log failed: {error}',file=sys.stderr,flush=True)
                try:child.wait(timeout=GUARD['poll_seconds'])
                except subprocess.TimeoutExpired:pass
            result=read(Path(job['output'])/'results.json')
            target=manifest['effective_target_frames'];maximum_batch=job['physical_rollout']*job['config']['num_envs']
            success=child.returncode==0 and result.get('state')=='completed' and target<=result.get('global_step',0)<target+maximum_batch and (Path(job['output'])/'final.pt').exists()
            job.update(state='completed' if success else 'failed',exit_code=child.returncode,
                ended_at=datetime.now().astimezone().isoformat(),global_step=result.get('global_step'),best_eval=result.get('best_eval'))
            state.update(state='running' if success else 'failed');write(group/'study_status.json',state)
            if not success:return 1
    state.update(state='comparing',active_job=None);write(group/'study_status.json',state)
    # Load the frozen source in a fresh process, so later workspace edits cannot
    # change the evaluation code while this multi-hour study is running.
    with (group/'comparison.stdout.log').open('wb') as out,(group/'comparison.stderr.log').open('wb') as err:
        evaluator=subprocess.run([sys.executable,'-u','-m','RL.qwop_ablation','--manifest',str(manifest_path),
            '--compare'],cwd=manifest['jobs'][0]['source_root'],stdout=out,stderr=err,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    if evaluator.returncode:
        state.update(state='failed',error='Post-training comparison failed',comparison_exit_code=evaluator.returncode)
        write(group/'study_status.json',state);return 1
    state.update(state='completed',completed_at=datetime.now().astimezone().isoformat());write(group/'study_status.json',state)
    return 0


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--manifest',type=Path);parser.add_argument('--preview',action='store_true')
    parser.add_argument('--preflight',action='store_true');parser.add_argument('--worker',type=int)
    parser.add_argument('--compare',action='store_true');args=parser.parse_args()
    if args.prepare:prepare();return 0
    if args.manifest is None:parser.error('--manifest is required')
    manifest=read(args.manifest)
    if args.preview:preview(manifest)
    elif args.preflight:preflight(manifest)
    elif args.worker is not None:worker(manifest,args.worker)
    elif args.compare:comparison(manifest)
    else:return supervisor(manifest,args.manifest.resolve())
    return 0


if __name__=='__main__':raise SystemExit(main())
