"""Two fresh fixed-court PPO learners; DuckLL is an evaluation-only dependency."""
from dataclasses import replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import time

from experiments.pikachu.mastery import read,write,now


def make_agents(manifest,device='cuda'):
    import numpy as np
    import torch
    from algorithms.ppo import PPOAgent
    from configs.schema import PPOConfig
    from runtime.model_hash import model_hash
    agents={}
    for side in ('left','right'):
        cfg=PPOConfig(**manifest['configs'][side]);torch.manual_seed(cfg.seed)
        agent=PPOAgent(cfg,device)
        if model_hash(agent.model)!=manifest['initial_model_sha256'][side]:raise RuntimeError('Fresh model mismatch')
        if agent.optimizer.state:raise RuntimeError('From-scratch optimizer must have no state')
        agents[side]=agent
    torch.manual_seed(manifest['trajectory_seed']);np.random.seed(manifest['trajectory_seed'])
    return agents


class SelfplayWorlds:
    """One shared physical world per court stream, with no bot action path."""
    def __init__(self,manifest,device='cuda'):
        import torch
        from games.pikachu_volleyball.cuda_simulator import CudaSimulator
        left,right=manifest['configs']['left'],manifest['configs']['right']
        if left['num_envs']!=right['num_envs'] or left['num_steps']!=right['num_steps']:
            raise ValueError('Both courts must collect the same physical trajectories')
        self.count=left['num_envs'];self.device=device
        self.generator=torch.Generator(device=device).manual_seed(manifest['trajectory_seed'])
        self.physics=CudaSimulator(self.count,device,streams=2,limit=manifest['training_max_rally_frames'],
            jitter=2,learner_side='alternate',serve='alternate',random_ball_x=False)

    def reset(self):
        import torch
        seeds=torch.randint(1,2**32,(self.count,),device=self.device,generator=self.generator)
        return self.physics.reset(seeds)

    def collect(self,agents,obs):
        import torch
        cfg=agents['left'].config;totals=torch.zeros(4,device=self.device)
        for t in range(cfg.num_steps):
            actions=torch.stack([agents[side].act(t,obs[index::2]) for index,side in enumerate(('left','right'))],1).flatten()
            obs,final,rewards,flags,frames,events=self.physics.step(actions)
            for index,side in enumerate(('left','right')):
                agents[side].record_outcomes(t,rewards[index::2],flags[index::2,0],
                    torch.zeros_like(flags[index::2,0]),final[index::2])
            done=flags[::2,0]
            totals+=torch.stack((done.sum(),(done&flags[::2,1]).sum(),
                (done&flags[1::2,1]).sum(),(done&flags[::2,2]).sum()))
        return obs,totals

    def close(self):self.physics.state=self.physics.raw=self.physics.other_obs=None


def evaluate_pair(agents,manifest,*,matches_per_profile,seed,serve_parity=0,evaluator=None):
    from envs.pikachu_volleyball.config import PikachuConfig
    if evaluator is None:
        from envs.pikachu_volleyball.evaluate_cuda import evaluate_cuda
        evaluator=evaluate_cuda
    start=time.perf_counter();results={}
    for index,side in enumerate(('left','right')):
        cfg=PikachuConfig(**manifest['evaluation_configs'][side])
        kwargs=dict(seed=seed)
        if matches_per_profile==1:kwargs['initial_serve']=index^serve_parity
        results[side]=evaluator(agents[side].model,replace(cfg,eval_episodes=matches_per_profile),**kwargs)
    rows=[r for result in results.values() for r in result['episodes']]
    return dict(matches=len(rows),wins=sum(r['win'] for r in rows),losses=sum(r['loss'] for r in rows),
        timeouts=sum(r['timeout'] for r in rows),win_rate=sum(r['win'] for r in rows)/len(rows),
        episodes=rows,by_side=results,matches_per_profile_per_model=matches_per_profile,
        seed=seed,serve_parity=serve_parity,elapsed_seconds=time.perf_counter()-start,
        evaluation_timeout_enabled=True,evaluation_frame_timeout_enabled=bool(manifest['evaluation_configs']['left']['eval_max_steps']),
        eval_max_steps=manifest['evaluation_configs']['left']['eval_max_steps'],repetition_detection_enabled=True)


def all_won(evaluation,matches_per_profile):
    from envs.pikachu_volleyball.mastery import VIDEO_ORDER
    rows=evaluation['episodes'];n=26*matches_per_profile
    if evaluation['matches']!=n or len(rows)!=n:raise ValueError('Wrong paired evaluation size')
    for side in ('left','right'):
        for profile in VIDEO_ORDER:
            selected=[r for r in rows if r.get('side')==side and r.get('opponent')==profile]
            if len(selected)!=matches_per_profile:raise ValueError('Wrong court/profile coverage')
            if matches_per_profile%2==0 and any(sum(r['initial_serve']==serve for r in selected)!=matches_per_profile//2 for serve in ('left','right')):
                raise ValueError('Unbalanced final initial serves')
    for row in rows:
        if (any(type(row.get(k)) is not bool for k in ('win','loss','timeout','completed')) or
                sum(row[k] for k in ('win','loss','timeout'))!=1 or row['completed']!=(row['win'] or row['loss'])):
            raise ValueError('Malformed paired match')
        if row['win'] and (row.get('points_for')!=15 or not 0<=row.get('points_against',-1)<15):
            raise ValueError('A win requires15points')
    for k,f in [('wins','win'),('losses','loss'),('timeouts','timeout')]:
        if evaluation[k]!=sum(r[f] for r in rows):raise ValueError('Outcome totals mismatch')
    return all(r['win'] and r['completed'] for r in rows)


def train(manifest,*,evaluator=None,max_updates_for_test=None,preflight=False):
    import numpy as np
    import torch
    from runtime.model_hash import model_hash
    from training.checkpoints import atomic_torch_save
    from training.metrics import measure_plasticity
    from runtime.memory import MemoryGate
    from torch.utils.tensorboard import SummaryWriter
    torch.set_num_threads(1);agents=make_agents(manifest);worlds=SelfplayWorlds(manifest)
    group=Path(manifest['group']);output=Path(manifest['jobs'][0]['output'])
    if not preflight:
        if output.exists():raise RuntimeError('Refusing existing self-play output')
        output.mkdir(parents=True);write(output/'config.json',manifest)
        if manifest.get('resume_from'):
            prior=Path(manifest['resume_from']['left']).parent
            if (prior/'tensorboard').exists():shutil.copytree(prior/'tensorboard',output/'tensorboard')
            if (prior/'learning.jsonl').exists():shutil.copy2(prior/'learning.jsonl',output/'learning.jsonl')
        (output/'startup_summary.txt').write_text('\n\n'.join(side+'\n'+str(a.model)+'\n'+json.dumps(a.config.to_dict(),indent=2) for side,a in agents.items()),encoding='utf-8')
    started=time.perf_counter();iteration=0;step=0;latest=best=full=None;best_wins=-1;gate=MemoryGate(group/'memory_gate.json')
    diagnostic={side:np.random.default_rng(a.config.seed^0x504c4153) for side,a in agents.items()}
    def status(state):
        elapsed=time.perf_counter()-started
        v=dict(state=state,iteration=iteration,global_step=step,physical_frames=step//2,
            timesteps_per_court=step//2,elapsed_seconds=elapsed,timesteps_per_second=step/max(elapsed,1e-9),
            physical_frames_per_second=step/2/max(elapsed,1e-9),latest_eval=latest,best_eval=best,
            latest_full_eval=full,training_opponent='current opposite-court policy only',duckll_training_transitions=0)
        write(output/'status.json',v);write(group/'study_status.json',dict(state=state,iteration=iteration,global_step=step))
        return v
    def save(label,evaluation):
        for side,a in agents.items():
            atomic_torch_save(dict(config=a.config.to_dict(),env_config=manifest['evaluation_configs'][side],
                model_state_dict=a.model.state_dict(),optimizer_state_dict=a.optimizer.state_dict(),
                global_step=step,side_timesteps=step//2,iteration=iteration,eval=evaluation,
                model_sha256=model_hash(a.model),training_opponent='selfplay_only',
                physical_state=worlds.physics.state,environment_rng=worlds.generator.get_state(),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),numpy_rng=np.random.get_state()),output/(label+'_'+side+'.pt'))
    def evaluate_current():
        nonlocal latest,best,full,best_wins
        save('pre_eval',latest)
        status('evaluating26');parity=(iteration//agents['left'].config.eval_interval-1)%2
        latest=dict(evaluate_pair(agents,manifest,matches_per_profile=1,seed=10001,serve_parity=parity,evaluator=evaluator),global_step=step,iteration=iteration)
        with (output/'evaluations26.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(latest)+'\n')
        if latest['wins']>best_wins:best=latest;best_wins=latest['wins'];save('best',best)
        save('latest',latest)
        for side,v in latest['by_side'].items():writer.add_scalar(side+'/eval26/win_rate',v['wins']/v['matches'],step//2)
        if all_won(latest,1):
            before={side:model_hash(a.model) for side,a in agents.items()};status('evaluating260')
            full=dict(evaluate_pair(agents,manifest,matches_per_profile=10,seed=20001,evaluator=evaluator),global_step=step,iteration=iteration)
            if before!={side:model_hash(a.model) for side,a in agents.items()}:raise RuntimeError('Evaluation changed weights')
            with (output/'evaluations260.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(full)+'\n')
            if all_won(full,10):
                save('final',full)
                from models.registry import build_model
                for side in agents:
                    ck=torch.load(output/('final_'+side+'.pt'),map_location='cpu',weights_only=False)
                    probe=build_model(ck['config']);probe.load_state_dict(ck['model_state_dict'])
                    if model_hash(probe)!=before[side]:raise RuntimeError('Final checkpoint differs from evaluated weights')
                write(output/'goal_certificate.json',dict(passed=True,model_sha256=before,selection26=latest,final260=full,
                    global_step=step,scope='Two from-scratch policies; current-court selfplay training only; DuckLL evaluation only'))
                status('completed');writer.close();return True
        return False
    try:
        obs=worlds.reset()
        resumed=None
        if manifest.get('resume_from') and not preflight:
            checkpoints={side:torch.load(path,map_location='cpu',weights_only=False) for side,path in manifest['resume_from'].items()}
            left=checkpoints['left'];right=checkpoints['right']
            if left['iteration']!=right['iteration'] or left['global_step']!=right['global_step']:
                raise RuntimeError('Court checkpoint counters differ')
            if not torch.equal(left['physical_state'],right['physical_state']):raise RuntimeError('Court physical states differ')
            for side,a in agents.items():
                ck=checkpoints[side]
                if ck['config']!=a.config.to_dict():raise RuntimeError('Resume changed PPO settings')
                a.model.load_state_dict(ck['model_state_dict']);a.optimizer.load_state_dict(ck['optimizer_state_dict'])
                if model_hash(a.model)!=ck['model_sha256']:raise RuntimeError('Resume model hash mismatch')
            worlds.physics.state.copy_(left['physical_state'].to('cuda'))
            worlds.generator.set_state(left['environment_rng'].cpu());obs=worlds.physics.observations()
            torch.set_rng_state(left['torch_rng'].cpu());torch.cuda.set_rng_state(left['cuda_rng'].cpu());np.random.set_state(left['numpy_rng'])
            iteration=int(left['iteration']);step=int(left['global_step'])
            started-=max(0.,time.time()-manifest['original_started_wall_time'])
            resumed=dict(iteration=iteration,global_step=step,model_hashes={side:model_hash(a.model) for side,a in agents.items()},
                model_optimizer_physics_rng_restored=True,checkpoint_paths=manifest['resume_from'])
            write(output/'resume_audit.json',resumed)
        if not preflight:
            write(output/'initialization_audit.json',dict(from_scratch=resumed is None,
                original_training_started_from_scratch=True,resumed=resumed is not None,
                initial_model_sha256=manifest['initial_model_sha256'],
                restored_model_sha256=None if resumed is None else resumed['model_hashes'],
                optimizer_state_entries={side:len(a.optimizer.state) for side,a in agents.items()},
                physical_worlds=worlds.count,learner_streams=2*worlds.count,
                config_identical_to_references=True,checkpoint_weights_loaded=resumed is not None))
        writer=None if preflight else SummaryWriter(str(output/'tensorboard'))
        if resumed is not None and manifest.get('resume_pending_evaluation'):
            if iteration%agents['left'].config.eval_interval:raise RuntimeError('Pending evaluation is not at an evaluation boundary')
            if evaluate_current():return 0
            status('running')
        while True:
            if not preflight:gate.wait()
            if (group/'stop_requested.json').exists():
                if not preflight:save('interrupted',latest);status('interrupted')
                raise RuntimeError('User stop request; checkpoint saved')
            iteration+=1
            obs,totals=worlds.collect(agents,obs)
            step+=sum(a.config.batch_size for a in agents.values())
            for index,(side,a) in enumerate(agents.items()):
                a.learn(a.compute_returns(obs[index::2]))
                if not all(torch.isfinite(p).all() for p in a.model.parameters()):raise RuntimeError('Nonfinite policy')
            if preflight:
                torch.cuda.synchronize();proof=dict(passed=True,discarded=True,from_scratch=True,
                    transitions=step,transitions_per_court=step//2,physical_frames=step//2,
                    elapsed_seconds=time.perf_counter()-started,physics_uses_duckll=False,
                    buffers_on_cuda=all(a.obs_buf.is_cuda and a.rewards_buf.is_cuda for a in agents.values()),
                    model_changed={side:model_hash(a.model)!=manifest['initial_model_sha256'][side] for side,a in agents.items()},
                    metrics={side:a.last_learning_metrics for side,a in agents.items()},
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
                if not all(proof['model_changed'].values()):raise RuntimeError('Preflight failed to update both courts')
                write(group/'preflight.json',proof);return proof
            done,left_wins,right_wins,timeouts=totals.cpu().tolist()
            with (output/'learning.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(dict(iteration=iteration,global_step=step,
                    by_side={side:a.last_learning_metrics for side,a in agents.items()},
                    rallies=done,left_wins=left_wins,right_wins=right_wins,timeouts=timeouts))+'\n')
            for side,a in agents.items():
                for key,v in a.last_learning_metrics.items():
                    if isinstance(v,(int,float)) and np.isfinite(v):writer.add_scalar(side+'/losses/'+key,v,step//2)
                if iteration==1 or iteration%a.config.plasticity_interval==0:
                    for key,v in measure_plasticity(a.model,a.obs_buf,diagnostic[side]).items():writer.add_scalar(side+'/plasticity/'+key,v,step//2)
            if done:
                for key,v in dict(left_win_rate=left_wins/done,right_win_rate=right_wins/done,timeout_rate=timeouts/done).items():writer.add_scalar('selfplay/'+key,v,step//2)
            if iteration%agents['left'].config.eval_interval==0 and evaluate_current():return 0
            value=status('running')
            if iteration==1 or iteration%10==0:print(json.dumps(dict(iteration=iteration,step=step,elapsed=value['elapsed_seconds'],latest_wins=latest['wins'] if latest else None)),flush=True)
            if max_updates_for_test and iteration>=max_updates_for_test:writer.close();raise RuntimeError('Test-only update limit')
    except BaseException as error:
        if not preflight:
            status('failed');write(group/'error.json',dict(error=repr(error)))
        raise
    finally:worlds.close()


def pipeline(manifest):
    import gc
    import torch
    from runtime.snapshot import source_hashes
    if source_hashes()!=read(Path(manifest['group'])/'source_manifest.json'):raise RuntimeError('Frozen source mismatch')
    torch.cuda.set_per_process_memory_fraction(manifest['cuda_allocator_fraction'])
    proof=train(manifest,preflight=True)
    gc.collect();torch.cuda.empty_cache()
    return train(manifest)


def prepare():
    import torch
    from configs.schema import PPOConfig
    from models.registry import build_model
    from runtime.model_hash import model_hash
    from runtime.snapshot import freeze_sources
    from runtime.paths import PROJECT_ROOT
    root=PROJECT_ROOT;plan=read(root/'measurements/pikachu_cuda_court_handoff.json')
    references={side:Path(plan[side]['output'])/'config.json' for side in ('left','right')}
    configs={side:read(path)['config'] for side,path in references.items()}
    evaluations={side:read(path)['env_config'] for side,path in references.items()}
    comparable={side:{k:v for k,v in cfg.items() if k not in ('model','seed')} for side,cfg in configs.items()}
    if comparable['left']!=comparable['right']:raise RuntimeError('Court PPO settings differ')
    for side,cfg in configs.items():
        PPOConfig(**cfg).validate()
        if cfg['model']!='pikachu_'+side+'_court':raise RuntimeError('Wrong fixed-court model')
        evaluations[side].update(eval_max_steps=0,eval_episodes=1)
    torch.set_num_threads(1);hashes={};diagrams={}
    for side,cfg in configs.items():
        torch.manual_seed(cfg['seed']);model=build_model(cfg);hashes[side]=model_hash(model);diagrams[side]=str(model)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');group=root/'measurements'/('pikachu_cuda_fresh_court_selfplay_'+stamp)
    output=root/'runs/pikachu-volleyball'/('ppo_cuda_fresh_left_right_selfplay_'+stamp)
    group.mkdir();(group/'runtime_bin').mkdir();(group/'validation').mkdir()
    origin=Path(plan['left']['group']);shutil.copy2(origin/'launch_detached.py',group/'launch_detached.py');shutil.copy2(origin/'runtime_bin/node.exe',group/'runtime_bin/node.exe')
    manifest=dict(pikachu_cuda_court_selfplay=True,project_root=str(root),group=str(group),baseline=plan['left']['output'],
        cuda_allocator_fraction=.5,configs=configs,evaluation_configs=evaluations,
        initial_model_sha256=hashes,trajectory_seed=configs['left']['seed'],training_max_rally_frames=1800,
        from_scratch=True,reference_configs={side:dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for side,path in references.items()},
        initialization='Both models and AdamW states freshly initialized. No checkpoint is read or transferred.',
        collection=dict(physical_worlds=configs['left']['num_envs'],learner_streams=2*configs['left']['num_envs'],
            transitions_per_court_per_iteration=PPOConfig(**configs['left']).batch_size,
            opponent='current opposite court policy only',duckll_training_probability=0,
            starts='original serves; ball x+/-12 and players x+/-4, no full-court random starts'),
        evaluation_protocol=dict(interval_iterations=10,screening_matches=26,final_matches=260,
            screening='13profiles * one match per court; own/opponent first serve alternates across evaluation iterations',
            final='13profiles *10matches per court,5each initial serve, no timeout;260/260 stops',
            no_training_between_screening_and_final=True,no_duckll_training_or_repair=True),
        jobs=[dict(source_root=str(group/'source'),output=str(output))])
    write(group/'manifest.json',manifest);write(group/'preview.json',dict(models=diagrams,configs=configs,
        initial_model_sha256=hashes,collection=manifest['collection'],evaluation_protocol=manifest['evaluation_protocol']))
    write(group/'source_manifest.json',freeze_sources(group/'source'))
    pointer=dict(group=str(group),output=str(output),manifest=str(group/'manifest.json'))
    write(group/'pointer.json',pointer);write(root/'measurements/pikachu_cuda_selfplay_prepared.json',pointer)
    print(json.dumps(dict(**pointer,preview=read(group/'preview.json')),indent=2));return pointer


if __name__=='__main__':prepare()
