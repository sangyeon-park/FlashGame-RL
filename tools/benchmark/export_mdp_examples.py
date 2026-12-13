"""Regenerate documentation examples from actual simulator transitions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import flashgame_rl
from envs.registry import resolve_config
from runtime.paths import PROJECT_ROOT

PARTS = ['torso','head','leftArm','leftCalf','leftFoot','leftForearm','leftThigh',
         'rightArm','rightCalf','rightFoot','rightForearm','rightThigh','hurdleBase','hurdleTop']
JOINTS = ['neck','leftShoulder','leftElbow','leftHip','leftKnee','leftAnkle',
          'rightShoulder','rightElbow','rightHip','rightKnee','rightAnkle','hurdleJoint']

def observation_schema(game):
    from importlib import import_module
    from envs.registry import task_package
    state=import_module(task_package(game)+'.state')
    return list(state.FEATURES) if game=='walk-the-stork' else list(state.feature_names())

def raw_state(game, env):
    if game == 'walk-the-stork': return dict(zip(('b','v','q'),env.raw.state[0].cpu().tolist()))
    if game == 'struggling':
        names = ('y','dy','tx','ty','rotation','speed','mode','character','rope','pose','level','count',
                 'nextway','button','click','block_types','block_x','queue','queue_length')
        return {key:np.asarray(getattr(env.raw,key))[0].tolist() for key in names}
    # Selected exported engine features, not a full Box2D serialization.
    state = {'torso_distance_m':float(env.raw._metrics[0,4]), 'torso_velocity_m_per_engine_second':float(env.raw._metrics[0,5])}
    if env.config.qwop_reward_mode == 'run':
        state['run_reward'] = json.loads(env.raw.ctx.eval('JSON.stringify(qwopRunReward(qwopDebug.games()[0],'+json.dumps(env.config.qwop_reward_options)+',true))'))
    return state

def main():
    torch.set_num_threads(1)
    destination = PROJECT_ROOT/'docs/mdp/examples'
    destination.mkdir(parents=True,exist_ok=True)
    schedules = {'walk-the-stork':[1,0,2,2,1,0],'struggling':[1,1,0,1,1,0], 'qwop':[0,1,3,5,0,8]}
    for game, actions in schedules.items():
        overrides = dict(qwop_workers=1,qwop_worker_mode='thread') if game == 'qwop' else {}
        config = resolve_config(game,**overrides)
        env = flashgame_rl.make_tensor_env(game,config=config,autoreset=False,seed=27)
        try:
            initial = env.reset(seed=27)
            initial_state = raw_state(game,env) if game != 'qwop' else dict(torso_distance_m_from_float32_obs=float(initial[0,0])*100, torso_velocity_m_per_engine_second_from_float32_obs=float(initial[0,observation_schema(game).index('torso.vx/20')])*2)
            if game == 'qwop': initial_state.update(run_reward=raw_state(game,env)['run_reward'])
            rows = [dict(frame=0, action=None, obs=initial[0].tolist(), state=initial_state)]
            for action in actions:
                result = env.step(torch.tensor([action]))
                obs = env.final_observations(result) if bool((result.terminated|result.truncated)[0]) else result.obs
                rows.append(dict(frame=int(result.episode_frames[0]),action=action,obs=obs[0].tolist(),
                    state=raw_state(game,env),reward=float(result.rewards[0]),terminated=bool(result.terminated[0]),
                    truncated=bool(result.truncated[0]),episode_return=float(result.episode_returns[0]),
                    score=None if result.episode_score is None else float(result.episode_score[0])))
                if bool((result.terminated|result.truncated)[0]): break
            schema = observation_schema(game)
            assert len(schema) == env.observation_dim
            paths = {'walk-the-stork':['games/walk_the_stork/simulator/physics.py','envs/walk_the_stork/env.py','envs/walk_the_stork/state.py','envs/walk_the_stork/reward.py'],
                     'struggling':['games/struggling/simulator/engine.py','envs/struggling/env.py','envs/struggling/state.py','envs/struggling/reward.py'],
                     'qwop':['games/qwop/html/runtimes/adapter.js','envs/qwop/html/native_state.js','envs/qwop/html/state.py','envs/qwop/html/reward.py','envs/qwop/html/reward.js',
                             'games/qwop/html/assets/QWOP.min.js','games/qwop/html/assets/assetbundle.parcel']}[game]
            report = dict(game=game,seed=27,scope='actual local simulator trace from original reset; no real-screen playback',
                          config=config.to_dict(),observation_schema=schema,transitions=rows,
                          source_sha256={path:hashlib.sha256((PROJECT_ROOT/path).read_bytes()).hexdigest() for path in paths})
            if game == 'qwop': report['reward_definition'] = config.qwop_run_reward_definition
            (destination/(game+'.json')).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
            print(game,[(r['frame'],r.get('reward'),r['state']) for r in rows[:4]],flush=True)
        finally: env.close()

if __name__ == '__main__': main()
