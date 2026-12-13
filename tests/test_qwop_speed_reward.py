"""Experimental movement factor; default reward and physical contracts stay intact."""
from runtime.paths import node_executable
import json
import contextlib
import io
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import torch
from configs.schema import EnvConfig
from envs.registry import resolve_config
from envs.qwop.html.env import VectorQWOPEnv
from runtime.paths import PROJECT_ROOT


class SpeedRewardTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg=resolve_config('qwop', task='humanoid+speed', qwop_workers=1,
                                qwop_worker_mode='thread', max_episode_steps=20,
                                eval_max_steps=20)

    def test_task_metadata_and_saved_config(self):
        self.cfg.validate()
        self.assertTrue(self.cfg.humanoid_reward)
        self.assertTrue(self.cfg.finite_qwop_task)
        self.assertFalse(self.cfg.completion_time_objective)
        self.assertEqual(self.cfg.humanoid_reward_name,'humanoid+speed')
        restored=EnvConfig(**self.cfg.to_dict())
        self.assertEqual(restored.qwop_run_reward_definition,self.cfg.qwop_run_reward_definition)
        self.assertEqual(self.cfg.qwop_run_reward_definition['time_cost_per_frame'],0)
        self.assertEqual(resolve_config('qwop').qwop_reward_mode,'run')

    def test_one_sixth_baseline_config_and_values(self):
        cfg=replace(self.cfg,qwop_run_speed_baseline=1/6)
        cfg.validate()
        self.assertEqual(cfg.qwop_reward_options['run_speed_baseline'],1/6)
        self.assertEqual(EnvConfig(**cfg.to_dict()).to_dict(),cfg.to_dict())
        self.assertNotIn('qwop_run_speed_baseline',self.cfg.to_dict())
        self.assertEqual(EnvConfig(**self.cfg.to_dict()).qwop_run_speed_baseline,.02)
        for value in [True,-.1,1.1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):replace(cfg,qwop_run_speed_baseline=value).validate()
        with self.assertRaises(ValueError):replace(cfg,qwop_reward_mode='run').validate()
        script="""
        const assert=require('assert/strict'),r=require('./envs/qwop/html/reward.js');
        for(const v of [-1,0,.5,1.5,2.5,3,4]){
          const x=Math.max(0,Math.min(v/3,1));
          const f=r.factors(2,1,1,v,{mode:'humanoid+speed',run_target_speed:3,run_speed_baseline:1/6});
          assert(Math.abs(f.move-(1+5*x*x)/6)<1e-15);
          assert.equal(r.factors(2,1,1,v,{mode:'humanoid+speed',run_target_speed:3}).move,.02+.98*x*x);
        }
        """
        subprocess.run([node_executable() or 'node','-e',script],cwd=PROJECT_ROOT,check=True)

    def test_move_values_and_unchanged_default(self):
        script="""
        const assert=require('assert/strict'),r=require('./envs/qwop/html/reward.js');
        for(const [v,expected] of [[-1,.02],[0,.02],[1.5,.265],[3,1],[4,1]]){
          const f=r.factors(2,1,1,v,{mode:'humanoid+speed',run_target_speed:3});
          assert(Math.abs(f.move-expected)<1e-12);
          assert.equal(f.height,1);assert.equal(f.upright,1);assert.equal(f.control,1);
          assert.equal(r.factors(2,1,1,v,{run_target_speed:3}).move,
                       (1+5*Math.max(0,Math.min(v/3,1)))/6);
        }
        console.log('ok');
        """
        p=subprocess.run([node_executable() or 'node','-e',script],cwd=PROJECT_ROOT,capture_output=True,text=True,check=True)
        self.assertEqual(p.stdout.strip(),'ok')

    def test_all_backends_same_reward_and_physics(self):
        reference_rewards=None
        for backend,mode,workers in [('node','thread',1),('embedded','thread',1),
                                     ('chrome','thread',1),('chrome','process',2)]:
            config=replace(self.cfg,qwop_backend=backend,qwop_worker_mode=mode,qwop_workers=workers)
            changed=VectorQWOPEnv(2,config,'cpu')
            old=None
            try:
                old=VectorQWOPEnv(2,replace(config,qwop_reward_mode='run',qwop_run_speed_baseline=.02),'cpu')
                torch.testing.assert_close(changed.reset(),old.reset(),rtol=0,atol=0)
                rewards=[];different=False;terminated=False
                for frame in range(25):
                    action=torch.tensor([4,(frame*7)%16])
                    a=changed.step(action);b=old.step(action)
                    for field in ('obs','terminated','truncated','episode_frames','episode_success'):
                        torch.testing.assert_close(getattr(a,field),getattr(b,field),rtol=0,atol=0)
                    done=a.terminated|a.truncated
                    if done.any():
                        terminated=True
                        torch.testing.assert_close(a.final_obs[done],b.final_obs[done],rtol=0,atol=0)
                    self.assertTrue(((a.rewards>=0)&(a.rewards<=1)).all())
                    different|=not torch.equal(a.rewards,b.rewards)
                    rewards.append(a.rewards.clone())
                self.assertTrue(terminated);self.assertTrue(different)
                values=torch.stack(rewards)
                if reference_rewards is None:reference_rewards=values
                else:torch.testing.assert_close(values,reference_rewards,rtol=1e-5,atol=1e-6)
            finally:
                changed.close()
                if old is not None:old.close()

    def test_chrome_partial_horizon_and_active_mask(self):
        import flashgame_rl
        config=replace(self.cfg,qwop_backend='chrome',max_episode_steps=2)
        env=flashgame_rl.make_tensor_env('qwop',num_envs=2,config=config)
        try:
            initial=env.reset().clone()
            env.step(torch.tensor([1,2]),active_mask=[True,False])
            result=env.step(torch.tensor([1,2]),active_mask=[True,False])
            self.assertEqual(result.terminated.tolist(),[True,False])
            self.assertFalse(result.truncated.any())
            self.assertEqual(float(result.rewards[1]),0.)
            torch.testing.assert_close(result.obs,initial,rtol=0,atol=0)
            self.assertFalse(torch.equal(result.final_obs[0],initial[0]))
        finally:env.close()

    def test_one_sixth_all_backends_and_physics(self):
        self.cfg=replace(self.cfg,qwop_run_speed_baseline=1/6)
        self.test_all_backends_same_reward_and_physics()

    def test_one_sixth_checkpoint_roundtrip(self):
        self.cfg=replace(self.cfg,qwop_run_speed_baseline=1/6)
        self.test_fresh_ppo_checkpoint_and_evaluation_roundtrip()

    def test_fresh_ppo_checkpoint_and_evaluation_roundtrip(self):
        from configs.schema import PPOConfig
        from training.trainers.on_policy import train
        from training.checkpoints import checkpoint_env_config
        from training.evaluators.qwop import evaluate_qwop
        from models.registry import build_model
        env=replace(self.cfg,max_episode_steps=3,eval_max_steps=3)
        config=PPOConfig(hidden_size=8,num_envs=2,num_steps=4,num_minibatches=2,
                         update_epochs=1,eval_interval=1,seed=431,layer_norm=True)
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            output=Path(folder)/'fresh_smoke'
            train(config,env,8,output,'training','cpu',baseline_episodes=1)
            saved=torch.load(output/'final.pt',map_location='cpu',weights_only=False)
            self.assertEqual(saved['env_config']['qwop_reward_mode'],'humanoid+speed')
            self.assertEqual(saved['env_config'].get('qwop_run_speed_baseline',.02),self.cfg.qwop_run_speed_baseline)
            self.assertEqual(saved['config']['action_dim'],16)
            self.assertTrue((output/'best.pt').exists())
            metadata=json.loads((output/'config.json').read_text(encoding='utf8'))
            self.assertIn('^2',metadata['reward_definition']['move'])
            model=build_model(saved['config']);model.load_state_dict(saved['model_state_dict'])
            metrics=evaluate_qwop(model,checkpoint_env_config(saved))
            self.assertAlmostEqual(metrics['ep_return'],saved['eval']['ep_return'])
            self.assertEqual(metrics['best_criterion'],'max_mean_episode_return')
            self.assertTrue(metrics['terminated']);self.assertFalse(metrics['truncated'])
