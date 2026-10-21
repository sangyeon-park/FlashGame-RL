"""Discarded, matched-workload timing of the three QWOP environments."""
import argparse,json,os,statistics,sys,time,traceback
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

def run(output):
    import numpy as np,psutil,torch
    from algorithms.registry import make_algorithm
    from configs.schema import PPOConfig
    from envs.registry import resolve_config,make_tensor_env
    import win32api,win32job
    torch.set_num_threads(1)
    node=Path(r'C:\Users\tkddu\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe')
    assert node.is_file();os.environ['PATH']=str(node.parent)+os.pathsep+os.environ.get('PATH','')
    paths={
        'HTML5':ROOT/'runs/qwop/ppo_speed_20261016_retry_square0_s2_seed2',
        'Flash':ROOT/'runs/qwop-flash/ppo_html5_record_seed2_direct_scratch_v2p5_20261020_141914',
        'LYiHub':ROOT/'runs/qwop-lyihub/ppo_classic100m_seed2_scratch_20261020_184211',
    }
    settings={name:json.loads((p/'config.json').read_text(encoding='utf8')) for name,p in paths.items()}
    live=paths['LYiHub']/'status.json'
    def live_status():return json.loads(live.read_text(encoding='utf8'))
    report=dict(started_at=datetime.now().astimezone().isoformat(),pid=os.getpid(),
        outside_inherited_job=not win32job.IsProcessInJob(win32api.GetCurrentProcess(),None),
        cpu=psutil.cpu_count(logical=True),physical_cores=psutil.cpu_count(logical=False),
        python=sys.version,torch=torch.__version__,device='cpu',torch_threads=1,node=str(node),
        live_training_before=live_status(),configs={n:dict(config=s['config'],env_config=s['env_config']) for n,s in settings.items()},
        protocol=dict(num_envs=128,action_repeat=1,random_seed=7321,env_warmup_batches=64,
            env_timed_batches=256,ppo_warmup_updates=2,ppo_timed_updates=8,repetitions=3,
            order='rotating Latin order',ppo_batch=4096,optimizer_steps_per_update=64,
            excludes='Startup, evaluation, logging, checkpoint writes and plasticity diagnostics excluded from timed regions',
            qualification='Concurrent with live LYiHub training; same actions do not produce identical trajectories across different physics. All fresh benchmark models discarded.'),
        rows=[])
    assert report['outside_inherited_job']
    rng=torch.Generator().manual_seed(7321)
    tape=torch.randint(0,16,(320,128),generator=rng)
    def write():
        temp=output/'report.tmp';temp.write_text(json.dumps(report,indent=2),encoding='utf8');temp.replace(output/'report.json')
    write()
    names=list(paths)
    for repetition in range(3):
        for name in names[repetition:]+names[:repetition]:
            s=settings[name];cfg=PPOConfig(**s['config']);assert (cfg.num_envs,cfg.num_steps,cfg.num_minibatches,cfg.update_epochs)==(128,32,32,2)
            envcfg=resolve_config(s['env_config']['game'],s['env_config'])
            env=None
            try:
                started=time.perf_counter();env=make_tensor_env(envcfg.game,128,'cpu',config=envcfg)
                env.reset();startup=time.perf_counter()-started
                for actions in tape[:64]:env.step(actions)
                episodes=0;individual=[];start=time.perf_counter()
                for actions in tape[64:]:
                    tick=time.perf_counter();result=env.step(actions);individual.append(time.perf_counter()-tick)
                    assert result.obs.shape==(128,cfg.observation_dim)
                    episodes+=int((result.terminated|result.truncated).sum())
                env_seconds=time.perf_counter()-start
                torch.manual_seed(2);np.random.seed(2)
                agent=make_algorithm(cfg,'cpu',game=envcfg.game);obs=env.reset();updates=[]
                for iteration in range(10):
                    row=dict(policy_seconds=0.,env_seconds=0.,record_seconds=0.)
                    start=time.perf_counter()
                    for t in range(32):
                        tick=time.perf_counter();action=agent.act(t,obs);row['policy_seconds']+=time.perf_counter()-tick
                        tick=time.perf_counter();r=env.step(action);row['env_seconds']+=time.perf_counter()-tick
                        tick=time.perf_counter();agent.record_outcomes(t,r.rewards,r.terminated,r.truncated,r.final_obs);row['record_seconds']+=time.perf_counter()-tick
                        obs=r.obs
                    tick=time.perf_counter();returns=agent.compute_returns(obs);row['returns_seconds']=time.perf_counter()-tick
                    tick=time.perf_counter();agent.learn(returns);row['learn_seconds']=time.perf_counter()-tick
                    row['total_seconds']=time.perf_counter()-start
                    assert torch.isfinite(obs).all() and all(torch.isfinite(p).all() for p in agent.model.parameters())
                    if iteration>=2:updates.append(row)
                sums={k:sum(u[k] for u in updates) for k in updates[0]}
                record=dict(environment=name,repetition=repetition,startup_seconds=startup,
                    env_only=dict(physical_frames=32768,seconds=env_seconds,frames_per_second=32768/env_seconds,
                        batch_latency_p50_ms=1000*statistics.median(individual),
                        batch_latency_p95_ms=1000*float(np.quantile(individual,.95)),episode_ends=episodes),
                    ppo=dict(physical_frames=32768,seconds=sums['total_seconds'],frames_per_second=32768/sums['total_seconds'],
                        seconds_by_phase=sums,updates=updates),cpu_percent=psutil.cpu_percent(interval=None))
                report['rows'].append(record);write()
                print(json.dumps({k:v for k,v in record.items() if k!='ppo'}),flush=True)
                print('ppo_fps',name,record['ppo']['frames_per_second'],flush=True)
                del agent
            finally:
                if env is not None:env.close()
    report['summary']={}
    for name in names:
        rows=[r for r in report['rows'] if r['environment']==name]
        report['summary'][name]=dict(env_frames_per_second=statistics.median(r['env_only']['frames_per_second'] for r in rows),
            env_fps_range=[min(r['env_only']['frames_per_second'] for r in rows),max(r['env_only']['frames_per_second'] for r in rows)],
            ppo_frames_per_second=statistics.median(r['ppo']['frames_per_second'] for r in rows),
            ppo_fps_range=[min(r['ppo']['frames_per_second'] for r in rows),max(r['ppo']['frames_per_second'] for r in rows)],
            ppo_phase_seconds_per_update={k:statistics.median(sum(r['ppo']['seconds_by_phase'][k] for r in rows)/24 for _ in [0]) for k in rows[0]['ppo']['seconds_by_phase']})
    report['live_training_after']=live_status();report['completed_at']=datetime.now().astimezone().isoformat();report['passed']=True;write()
    print(json.dumps(report['summary'],indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    # WMI has no console handles; bind the Python streams explicitly.
    sys.stdout=open(a.output/'stdout.log','w',buffering=1,encoding='utf8')
    sys.stderr=open(a.output/'stderr.log','w',buffering=1,encoding='utf8')
    try:run(a.output)
    except BaseException:
        traceback.print_exc();raise
