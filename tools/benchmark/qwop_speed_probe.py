"""Measure native reward/physics factors from a frozen, original-start policy."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from envs.qwop.html.env import VectorQWOPEnv
from models.registry import build_model
from training.checkpoints import checkpoint_env_config


@torch.no_grad()
def probe(checkpoint_path, output):
    checkpoint_path=Path(checkpoint_path);output=Path(output)
    if output.exists():raise ValueError('Probe output already exists; preserve prior evidence')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    config=checkpoint_env_config(checkpoint)
    model=build_model(checkpoint['config']);model.load_state_dict(checkpoint['model_state_dict']);model.eval()
    config=replace(config,qwop_workers=1,qwop_worker_mode='thread',qwop_backend='chrome')
    env=VectorQWOPEnv(1,config,'cpu')
    rows=[];policy_rows=[]
    try:
        env.set_autoreset(False)
        constants=env.ctx.eval('''(()=>{const s=qwopDebug.R['box2D.common.B2Settings'];
            return {maxTranslation:s.b2_maxTranslation,maxRotation:s.b2_maxRotation,
                    maxLinearCorrection:s.b2_maxLinearCorrection,worldScale:10,dt:.04};})()''')
        env.ctx.eval('''globalThis.probeRows=[];globalThis.probeOriginalStep=qwopStep;
        globalThis.qwopStep=function(mask=null){const ret=probeOriginalStep(mask);
          const g=qwopDebug.games()[0],d=qwopRunReward(g,rewardOptions,true);
          probeRows.push({...d,frame:frames[0],distance:g.fastBodies[0].getWorldCenter().x/10,
            score:g.score,ended:!!g.gameEnded,success:!!g.jumpLanded&&!g.fallen,
            torque:QWOP_RUN_MOTORS.map(n=>g[n].m_motorForce),
            joint_speed:QWOP_RUN_MOTORS.map(n=>g[n].m_bodyB.m_angularVelocity-g[n].m_bodyA.m_angularVelocity),
            torso_speed_mps:g.fastBodies[0].getLinearVelocity().x*.04*30/10,
            native_base_return:returns[0]});return ret;};true''')
        obs=env.reset()
        for _ in range(config.eval_max_steps or 7500):
            logits=model(obs)
            distribution=torch.distributions.Categorical(logits=logits)
            action=logits.argmax(dim=1)
            policy_rows.append(dict(action=int(action[0]),entropy=float(distribution.entropy()[0]),
                                    greedy_probability=float(distribution.probs[0,action[0]])))
            result=env.step(action);obs=result.obs
            if result.terminated[0] or result.truncated[0]:break
        rows=env.ctx.eval('probeRows')
    finally:
        env.close()
    if not rows:raise RuntimeError('No transition evidence')
    output.mkdir(parents=True)
    v=np.array([r['speed_mps'] for r in rows]);raw=np.array([r['reward'] for r in rows])
    segments={}
    for lo,hi in [(0,10),(10,50),(50,90),(90,110)]:
        points=[r for r in rows if lo<=r['distance']<hi]
        if points:segments[f'{lo}-{hi}m']=dict(frames=len(points),
            mean_speed=float(np.mean([r['speed_mps'] for r in points])),
            saturation_fraction=float(np.mean([r['speed_mps']>=config.qwop_run_target_speed for r in points])))
    report=dict(checkpoint=str(checkpoint_path.resolve()),
        checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        checkpoint_step=checkpoint['global_step'],config=checkpoint['config'],env_config=config.to_dict(),
        scope='Fresh original-start greedy policy, original Chrome float64 physics, no state injection',
        frame_count=len(rows),seconds=len(rows)/30,success=rows[-1]['success'],
        expected_frames=checkpoint.get('eval',{}).get('frames'),last=rows[-1],physics_constants=constants,
        mean_speed=float(v.mean()),median_speed=float(np.median(v)),p95_speed=float(np.percentile(v,95)),
        max_speed=float(v.max()),saturation_fraction=float(np.mean(v>=config.qwop_run_target_speed)),
        mean_factors={f:float(np.mean([r['factors'][f] for r in rows])) for f in ['height','upright','control','move']},
        humanoid_return=float(raw.sum()),
        mean_policy_entropy=float(np.mean([r['entropy'] for r in policy_rows])),
        mean_greedy_probability=float(np.mean([r['greedy_probability'] for r in policy_rows])),
        segments=segments)
    (output/'trajectory.json').write_text(json.dumps(rows),encoding='utf8')
    (output/'policy.json').write_text(json.dumps(policy_rows),encoding='utf8')
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    if report['expected_frames'] is not None and len(rows)!=report['expected_frames']:
        raise RuntimeError('Replay frame count differs from the saved evaluation; preserve divergence evidence')
    print(json.dumps({k:v for k,v in report.items() if k not in ['config','env_config','last']},indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    torch.set_num_threads(1)
    probe(args.checkpoint,args.output)
