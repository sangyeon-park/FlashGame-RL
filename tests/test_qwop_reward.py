"""A fall after jumpLanded must not count as a clean finish on either V8 backend."""

from runtime.paths import PROJECT_ROOT, resource_path
import json
from dataclasses import replace
from pathlib import Path
import unittest
import torch
from configs.schema import EnvConfig
from envs.qwop.html.env import VectorQWOPEnv


class RewardTests(unittest.TestCase):
    def test_clean_landing_and_post_jump_fall(self):
        settings = json.loads((resource_path('RL/qwop_env.json')).read_text())
        # This test injects synthetic terminal flags directly into one JS context.
        # Process mode is checked separately with fresh-start trajectory parity.
        cfg = replace(EnvConfig(**settings),qwop_workers=1,qwop_worker_mode='thread',
                      qwop_reward_mode='progress',
                      death_reward=-5.,qwop_time_penalty=.01,qwop_success_reward=20.,qwop_progress_cap=None)
        self.assertEqual(cfg.death_reward, -5.)
        for backend in ('embedded', 'chrome'):
            with self.subTest(backend=backend):
                env = VectorQWOPEnv(1, cfg, 'cpu', backend=backend)
                try:
                    for landed, fallen, expected in ((True,False,20.), (True,True,-5.), (False,True,-5.)):
                        env.reset()
                        start = env.ctx.eval('qwopDebug.games()[0].fastBodies[0].getPosition().x/10')
                        env.ctx.eval('Object.assign(qwopDebug.games()[0], '+json.dumps(
                            dict(gameEnded=True, jumpLanded=landed, fallen=fallen))+'); true')
                        outcome = env.step(torch.tensor([0]))
                        self.assertTrue(outcome.terminated[0])
                        self.assertEqual(bool(outcome.episode_success[0]), landed and not fallen)
                        self.assertAlmostEqual(float(outcome.rewards[0]),
                            float(outcome.episode_distance[0])-start-.01+expected, places=5)
                finally:
                    env.close()

    def test_speed_reward_cap_backward_motion_and_terminal_rules(self):
        from py_mini_racer import MiniRacer
        with MiniRacer() as ctx:
            ctx.eval((resource_path('RL/qwop_reward.js')).read_text(encoding='utf8'))
            opts=json.dumps(dict(time_penalty=.03,success_reward=50,progress_cap=100))
            for start,end,ended,success,expected in [
                (99.9,100.2,False,False,.07),
                (100.2,103.,False,False,-.03),
                (100.2,99.8,False,False,-.23),
                (103.,103.,True,True,49.97),
                (103.,103.,True,False,-20.03)]:
                value=ctx.eval(f'qwopFrameReward({start},{end},{json.dumps(ended)},{json.dumps(success)},-20,{opts})')
                self.assertAlmostEqual(value,expected,places=9)

    def test_new_reward_changes_returns_without_changing_physics(self):
        from envs.qwop.html.backends import VectorChromeQWOPEnv
        settings=json.loads((resource_path('RL/qwop_env.json')).read_text())
        new=replace(EnvConfig(**settings),qwop_reward_mode='progress',qwop_workers=1,qwop_worker_mode='thread',max_episode_steps=80,
            death_reward=-20.,qwop_time_penalty=.03,qwop_success_reward=50.,qwop_progress_cap=100.)
        old=replace(new,death_reward=-5.,qwop_time_penalty=.01,qwop_success_reward=20.,qwop_progress_cap=None)
        a=VectorChromeQWOPEnv(3,old,'cpu');self.addCleanup(a.close)
        b=VectorChromeQWOPEnv(3,new,'cpu');self.addCleanup(b.close)
        start=a.reset()[:,0];self.assertTrue(torch.equal(a.reset(),b.reset()))
        previous=a.ctx.eval('qwopDebug.games().map(g=>g.fastBodies[0].getPosition().x/10)')
        changed=0
        for frame in range(120):
            actions=torch.tensor([frame%16,(frame+5)%16,(frame+11)%16])
            x,y=a.step(actions),b.step(actions)
            for name in ['obs','terminated','truncated','episode_distance','episode_score','episode_success']:
                self.assertTrue(torch.equal(getattr(x,name),getattr(y,name)),name)
            for i in range(3):
                expected=min(float(y.episode_distance[i]),100)-min(previous[i],100)-.03
                if y.terminated[i]:expected+=50 if y.episode_success[i] else -20
                self.assertAlmostEqual(float(y.rewards[i]),expected,places=5)
            changed+=int(torch.count_nonzero(x.rewards!=y.rewards))
            previous=a.ctx.eval('qwopDebug.games().map(g=>g.fastBodies[0].getPosition().x/10)')
        self.assertGreater(changed,0)

    def test_finite_episode_total_ranks_finish_time_and_equalizes_failures(self):
        from py_mini_racer import MiniRacer
        with MiniRacer() as ctx:
            ctx.eval((resource_path('RL/qwop_reward.js')).read_text(encoding='utf8'))
            ctx.eval('''globalThis.episodeReturn=(frames,success,truncated)=>{
              const options={mode:'completion_time',horizon_frames:7500,potential_scale:1};
              let previous=.25,total=0;
              for(let frame=1;frame<=frames;frame++){
                // Include backward motion and distances beyond the cap.
                const current=110*frame/frames+2*Math.sin(frame);
                total+=qwopFrameReward(previous,current,frame===frames&&!truncated,
                    success,-20,options,frame,frame===frames&&truncated);
                previous=current;
              }return total;
            }''')
            for frames,success,truncated in [(2400,True,False),(2863,True,False),
                    (3126,True,False),(50,False,False),(3000,False,False),
                    (37,False,True),(7500,False,True)]:
                total=ctx.eval(f'episodeReturn({frames},{json.dumps(success)},{json.dumps(truncated)})')
                expected=(1-frames/7500 if success else -1)-.0025
                self.assertAlmostEqual(total,expected,places=11)

    def test_actual_timeout_and_autoreset_have_no_learning_bootstrap(self):
        from algorithms.ppo import PPOAgent
        from configs.schema import PPOConfig
        torch.set_num_threads(1)
        cfg=replace(EnvConfig(**json.loads((resource_path('RL/qwop_completion_time_env.json')).read_text())),
                    qwop_potential_scale=.1,qwop_workers=1,qwop_worker_mode='thread',max_episode_steps=3,eval_max_steps=3)
        for backend in ('chrome','embedded'):
            with self.subTest(backend=backend):
                env=VectorQWOPEnv(2,cfg,'cpu',backend=backend);self.addCleanup(env.close)
                initial=env.reset();initial_distance=env.ctx.eval('qwopDebug.games()[0].fastBodies[0].getPosition().x/10')
                for _ in range(3):outcome=env.step(torch.zeros(2,dtype=torch.long))
                self.assertTrue(outcome.truncated.all());self.assertFalse(outcome.terminated.any())
                torch.testing.assert_close(outcome.obs,initial,rtol=0,atol=0)
                # Public tensors are float32; the engine accumulates float64.
                self.assertAlmostEqual(float(outcome.episode_returns[0]),-1-.1*initial_distance/100,delta=1e-7)
                self.assertAlmostEqual(float(env._metrics[0,6]),-1-.1*initial_distance/100,places=12)
                agent=PPOAgent(PPOConfig(num_envs=2,num_steps=1,num_minibatches=1,
                    hidden_size=8,observation_dim=env.observation_dim,action_dim=16,gamma=1.),'cpu')
                agent.model.get_value=lambda obs:torch.full((2,1),100.)
                agent.record_outcomes(0,outcome.rewards,cfg.learning_terminated(outcome.terminated,outcome.truncated),
                                      outcome.truncated,outcome.final_obs)
                _,returns=agent.compute_returns(outcome.obs)
                torch.testing.assert_close(returns[0],outcome.rewards.to(torch.float32),rtol=0,atol=0)

    def test_completion_mode_keeps_physics_and_native_terminal_flags(self):
        from envs.qwop.html.backends import VectorChromeQWOPEnv
        old=replace(EnvConfig(**json.loads((resource_path('RL/qwop_env.json')).read_text())),
                    qwop_reward_mode='progress',qwop_workers=1,qwop_worker_mode='thread',max_episode_steps=37)
        new=replace(old,qwop_reward_mode='completion_time',qwop_potential_scale=1.)
        a=VectorChromeQWOPEnv(3,old,'cpu');self.addCleanup(a.close)
        b=VectorChromeQWOPEnv(3,new,'cpu');self.addCleanup(b.close)
        self.assertTrue(torch.equal(a.reset(),b.reset()))
        for frame in range(120):
            actions=torch.tensor([frame%16,(frame+5)%16,(frame+11)%16])
            x,y=a.step(actions),b.step(actions)
            for name in ['obs','final_obs','terminated','truncated','episode_distance','episode_score','episode_success']:
                if getattr(x,name) is None:self.assertIsNone(getattr(y,name))
                else:self.assertTrue(torch.equal(getattr(x,name),getattr(y,name)),name)

    def test_unshaped_completion_supports_discounted_pqn_but_legacy_shaping_does_not(self):
        from configs.schema import PPOConfig, PQNConfig
        cfg=replace(EnvConfig(**json.loads((resource_path('RL/qwop_completion_time_env.json')).read_text())),qwop_potential_scale=0.)
        cfg.validate_training_objective(PQNConfig(gamma=.999,final_epsilon=.1))
        with self.assertRaisesRegex(ValueError,'gamma=1'):
            replace(cfg,qwop_potential_scale=.1).validate_training_objective(PPOConfig())
        cfg.validate_training_objective(PPOConfig(gamma=1.))

    def test_new_default_has_exact_unshaped_completion_return_and_pqn_timeout_target(self):
        from py_mini_racer import MiniRacer
        from algorithms.pqn import PQNAgent
        from configs.schema import PQNConfig
        cfg=replace(EnvConfig(**json.loads((resource_path('RL/qwop_completion_time_env.json')).read_text())),qwop_potential_scale=0.)
        self.assertTrue(cfg.completion_time_objective)
        self.assertEqual(cfg.qwop_potential_scale,0.)
        with MiniRacer() as ctx:
            ctx.eval((resource_path('RL/qwop_reward.js')).read_text(encoding='utf8'))
            for frames,success,truncated in [(2400,True,False),(2676,True,False),
                    (50,False,False),(3000,False,False),(7500,False,True)]:
                opts=json.dumps(cfg.qwop_reward_options)
                total=ctx.eval(f'''(()=>{{let total=0;for(let t=1;t<={frames};t++)
                    total+=qwopFrameReward(0,120,t==={frames}&&!{json.dumps(truncated)},
                    {json.dumps(success)},-20,{opts},t,t==={frames}&&{json.dumps(truncated)});
                    return total;}})()''')
                self.assertAlmostEqual(total,1-frames/7500 if success else -1,places=11)
        agent=PQNAgent(PQNConfig(num_envs=1,num_steps=1,num_minibatches=1,
            hidden_size=8,observation_dim=288,action_dim=16,gamma=.999,final_epsilon=.1),'cpu')
        # A finite timeout must not bootstrap the value of the autoreset episode.
        agent.model.forward=lambda obs:torch.full((len(obs),16),100.)
        terminal=torch.tensor([False]);truncated=torch.tensor([True]);reward=torch.tensor([-.4])
        agent.record_outcomes(0,reward,cfg.learning_terminated(terminal,truncated),
            truncated,torch.zeros(1,288))
        torch.testing.assert_close(agent.compute_returns(torch.zeros(1,288))[0],reward)
