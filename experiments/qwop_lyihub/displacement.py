"""Validate and prepare the explicitly authorized torso-displacement task."""
from pathlib import Path
import argparse,ctypes as c,hashlib,json,math
from datetime import datetime

def task_config(curve='square'):
    from envs.registry import resolve_config
    if curve not in ('square','linear'):raise ValueError('Unknown reward curve')
    return resolve_config('qwop-lyihub',task='upright_speed_displacement'+('_linear' if curve=='linear' else ''))

def source_hashes(root):
    names=['envs/qwop_lyihub/config.py','envs/qwop_lyihub/env.py','envs/qwop_lyihub/state.py',
        'envs/qwop_lyihub/reward.py','envs/qwop_lyihub/evaluate.py','envs/qwop_lyihub/__init__.py',
        'games/qwop_lyihub/runtime.py','training/extensions.py','envs/interfaces.py','envs/adapters.py']
    return {n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names}

def validate(output,curve='square'):
    import numpy as np,torch
    from runtime.paths import PROJECT_ROOT as root
    from envs.qwop_lyihub.env import LYiHubBatch
    from envs.qwop_lyihub.reward import torso_position_m
    from games.qwop_lyihub.runtime import VENDOR,provenance
    identity=provenance()
    for n,h in identity['upstream_files'].items():assert hashlib.sha256((VENDOR/n).read_bytes()).hexdigest()==h,n
    class Course(c.Structure):_fields_=[('struct_size',c.c_uint32),('game_mode',c.c_uint32)]
    class Body(c.Structure):_fields_=[(n,c.c_float) for n in ['x','y','angle_degrees','velocity_x','velocity_y']]
    class Frame(c.Structure):
        _fields_=[('struct_size',c.c_uint32),('body_count',c.c_uint32),('bodies',Body*12)]+[(n,c.c_float) for n in ['score','sim_time','view_target_x','hurdle_location','long_jump_distance','long_jump_landing_body_x']]+[('active_hurdle_count',c.c_uint32)]+[(n,c.c_uint8) for n in ['failed','jumped','jump_landed','race_finished','left_foot_grounded','right_foot_grounded','long_jump_landing_started','long_jump_exited_sand']]
    dll=c.CDLL(str(VENDOR/'bin/running_physics.dll'))
    for n,args in [('rg_create',[c.POINTER(c.c_void_p)]),('rg_reset',[c.c_void_p,c.POINTER(Course)]),
        ('rg_step',[c.c_void_p,c.c_uint8]),('rg_read_frame',[c.c_void_p,c.POINTER(Frame)]),('rg_destroy',[c.c_void_p])]:getattr(dll,n).argtypes=args
    dll.rg_destroy.restype=None
    def read(handle):
        f=Frame();f.struct_size=c.sizeof(f);assert dll.rg_read_frame(handle,c.byref(f))==0 and f.body_count==12
        return f
    torch.set_num_threads(1);cfg=task_config(curve);records=[];maximum=dict(position_m=0.,speed_mps=0.,reward=0.)
    tape=np.load(root/'measurements/qwop_lyihub_record_diagnosis_20261020/lyihub_best_trajectory.npz')['actions'].tolist()
    cases={**{'constant_'+str(a):[a]*300 for a in range(16)},'old_native_best_tape':tape,'actual250second_W_timeout':[2]*7500,
        'alternating':[5 if i//10%2==0 else 10 for i in range(500)],'random7321':np.random.default_rng(7321).integers(0,16,500).tolist()}
    if curve=='linear':cases['square_best_fast_tape']=np.load(root/'measurements/qwop_lyihub_displacement_diagnosis_20261021/best_fast_trajectory.npz')['actions'].tolist()
    total=0
    for label,actions in cases.items():
        handle=c.c_void_p();assert dll.rg_create(c.byref(handle))==0
        env=LYiHubBatch(cfg,1,'cpu',autoreset=False)
        try:
            assert dll.rg_reset(handle,c.byref(Course(c.sizeof(Course),0)))==0
            env.reset();f=read(handle);previous_x=float(f.bodies[5].x)/400;initial_x=torso_position_m(env.observations[0]);running=0.
            for frame,action in enumerate(actions,1):
                assert dll.rg_step(handle,int(action))==0
                f=read(handle);r=env.step([action]);raw=env.observations[0]
                x=float(f.bodies[5].x)/400;v=30*(x-previous_x)
                u=max(0.,min((1-math.sin(float(f.bodies[5].angle_degrees)*math.pi/180))/1.9,1.))
                ratio=max(0.,min(v/cfg.target_speed,1.))
                reference=u*((1.+5.*ratio)/6. if curve=='linear' else ratio**2)
                maximum['position_m']=max(maximum['position_m'],abs(torso_position_m(raw)-x))
                maximum['speed_mps']=max(maximum['speed_mps'],abs(float(r.velocity[0])-v))
                maximum['reward']=max(maximum['reward'],abs(float(r.rewards[0])-reference))
                assert bool(r.terminated[0])==bool(f.failed or f.jump_landed)
                assert bool(r.truncated[0])==(frame>=7500)
                assert bool(r.episode_success[0])==bool(f.jump_landed and not f.failed and frame<7500)
                assert float(r.episode_score[0])==float(f.score)
                assert float(r.episode_time[0])==float(f.sim_time)
                assert abs(raw[27]-float(f.bodies[5].angle_degrees)*math.pi/180)<2e-6
                running+=float(r.rewards[0]);assert abs(float(r.episode_returns[0])-running)<1e-3
                previous_x=x;total+=1
                if r.terminated[0] or r.truncated[0]:break
            records.append(dict(case=label,frames=frame,score=float(r.episode_score[0]),time=float(r.episode_time[0]),
                success=bool(r.episode_success[0]),terminated=bool(r.terminated[0]),truncated=bool(r.truncated[0])))
        finally:env.close();dll.rg_destroy(handle)
    assert maximum['position_m']<2e-5 and maximum['speed_mps']<.002 and maximum['reward']<.002,maximum
    assert next(r for r in records if r['case']=='old_native_best_tape')['frames']==2195
    assert next(r for r in records if r['case']=='actual250second_W_timeout')['time']==250.
    if curve=='linear':assert next(r for r in records if r['case']=='square_best_fast_tape')['frames']==1715
    result=dict(passed=True,task_config=cfg.to_dict(),source_sha256=source_hashes(root),dll_sha256=identity['dll_sha256'],
        original_upstream_files_unchanged=True,physics_reference='Unmodified DLL public rg_* API, independent native handles; no internal data access',
        compared_physical_frames=total,cases=records,max_error_against_public_absolute_coordinates=maximum,
        reward_curve=curve,reward='upright * '+('(1+5*clip(v/3,0,1))/6' if curve=='linear' else 'clip(v/3,0,1)^2'),
        qualification='Position reconstructed from float32 camera-relative native fields; tiny coordinate roundoff is measured against public absolute x. Native reward and120s truncation are deliberately replaced, physics is unchanged.')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2),flush=True)

def prepare(validation,curve='square'):
    import torch
    from configs.schema import PPOConfig
    from runtime.paths import PROJECT_ROOT as root
    from runtime.snapshot import freeze_sources
    from runtime.rollout_study import model_hash
    from models.registry import build_model
    from envs.qwop_lyihub.env import LYiHubBatch
    evidence=json.loads(Path(validation).read_text(encoding='utf8'));cfg=task_config(curve)
    assert evidence['passed'] and evidence['task_config']==cfg.to_dict()
    assert evidence['source_sha256']==source_hashes(root),'Source changed after validation'
    baseline=root/('runs/qwop-lyihub/ppo_displacement_v3_seed2_scratch_20261021_004752' if curve=='linear' else 'runs/qwop-lyihub/ppo_classic100m_seed2_relu_normalized_scratch_20261020_203924')
    previous=json.loads((baseline/'config.json').read_text(encoding='utf8'));learner=PPOConfig(**previous['config'])
    if curve=='linear':
        differences={k:(previous['env_config'].get(k),v) for k,v in cfg.to_dict().items() if previous['env_config'].get(k)!=v}
        assert differences=={'reward_mode':('upright_speed_displacement_v1','upright_speed_displacement_linear_v1')}
    learner.validate();torch.set_num_threads(1);torch.manual_seed(2);model=build_model(learner.to_dict())
    initial=model_hash(model);assert initial==previous['initial_model_sha256']
    env=LYiHubBatch(cfg,128,'cpu')
    try:
        obs=env.reset()
        with torch.no_grad():
            logits=model(obs);d=torch.distributions.Categorical(logits=logits)
            entropy=float(d.entropy().mean());prob=float(d.probs.max())
        assert entropy>2.5 and prob<.2
    finally:env.close()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');label='displacement_linear' if curve=='linear' else 'displacement'
    group=root/'measurements'/('qwop_lyihub_'+label+'_scratch_'+stamp)
    group.mkdir(parents=True,exist_ok=False);output=root/'runs/qwop-lyihub'/('ppo_'+label+'_v3_seed2_scratch_'+stamp)
    source=group/'source';hashes=freeze_sources(source)
    preview=dict(model=str(model),parameter_count=sum(p.numel() for p in model.parameters()),config=learner.to_dict(),env_config=cfg.to_dict(),
        initial_model_sha256=initial,total_timesteps=previous['requested_total_timesteps'],
        initial_policy_entropy=entropy,initial_max_action_probability=prob,
        comparison=('Only reward_mode differs from completed displacement-square run: (1+5*clip(v/3,0,1))/6 instead of clip(v/3,0,1)^2. All35 learner fields, native physics, torso displacement velocity, normalization, V3, height/control1, horizon and bootstrap identical. Fresh seed2 model/optimizer.' if curve=='linear' else 'All35 learner fields identical to completed normalized/ReLU LYiHub; fresh seed2 model/optimizer. Different displacement task.'),
        reward_curve=curve)
    manifest=dict(qwop_lyihub_study=True,experiment=cfg.reward_mode,group=str(group),baseline=str(baseline),project_root=str(root),
        baseline_checkpoint_sha256={n:hashlib.sha256((baseline/(n+'.pt')).read_bytes()).hexdigest() for n in ['best','best_fast','final'] if (baseline/(n+'.pt')).exists()},
        initial_model_sha256=initial,parity_gate=str(group/'task_validation.json'),jobs=[dict(source_root=str(source),output=str(output),
        config=learner.to_dict(),env_config=cfg.to_dict(),requested_total_timesteps=previous['requested_total_timesteps'])])
    for name,data in [('manifest.json',manifest),('preview.json',preview),('source_hashes.json',hashes),('task_validation.json',evidence)]:
        (group/name).write_text(json.dumps(data,indent=2),encoding='utf8')
    print(json.dumps(dict(group=str(group),output=str(output),preview=preview),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group(required=True);m.add_argument('--validate',action='store_true');m.add_argument('--prepare',action='store_true')
    p.add_argument('--output',type=Path);p.add_argument('--validation',type=Path);p.add_argument('--curve',choices=['square','linear'],default='square');a=p.parse_args()
    if a.validate:
        if a.output is None:p.error('--validate requires --output')
        validate(a.output,a.curve)
    else:
        if a.validation is None:p.error('--prepare requires --validation')
        prepare(a.validation,a.curve)
