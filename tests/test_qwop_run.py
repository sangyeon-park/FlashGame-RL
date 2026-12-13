"""Run reward contracts, native backends and checkpoint selection."""
from runtime.paths import node_executable
import contextlib
import io
import json
import math
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
import flashgame_rl
from configs.schema import PQNConfig, PPOConfig
from configs.off_policy import SACConfig, FastConfig
from envs.registry import resolve_config
from envs.qwop.html.env import VectorQWOPEnv, is_better_qwop_evaluation, RUN_BEST_CRITERION, BEST_CRITERION
from runtime.paths import PROJECT_ROOT


class QWOPRunTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config=resolve_config('qwop',qwop_workers=1,qwop_worker_mode='thread',
            max_episode_steps=60,eval_max_steps=6)

    def test_default_validation_and_legacy_config(self):
        self.assertEqual(self.config.qwop_reward_mode,'run')
        self.assertEqual(self.config.qwop_run_target_speed,100/45.530)
        self.assertTrue(self.config.finite_qwop_task)
        self.assertFalse(self.config.completion_time_objective)
        for field in ('qwop_run_head_height','qwop_run_target_speed','qwop_run_control_margin_ratio'):
            for value in (0,-1,math.inf,math.nan,True):
                with self.assertRaises(ValueError):replace(self.config,**{field:value}).validate()
        from training.checkpoints import checkpoint_env_config
        old=replace(self.config,max_episode_steps=7500,eval_max_steps=7500).to_dict();old['qwop_reward_mode']='completion_distance'
        for name in list(old):
            if name.startswith('qwop_run_'):old.pop(name)
        restored=checkpoint_env_config({'config':{'observation_dim':253},'env_config':old})
        self.assertEqual(restored.qwop_reward_mode,'completion_distance')
        self.assertTrue(restored.completion_time_objective)
        old.pop('qwop_reward_mode')
        self.assertEqual(checkpoint_env_config({'config':{'observation_dim':253},'env_config':old}).qwop_reward_mode,'progress')

    def test_native_geometry_and_formula_audit(self):
        result=subprocess.run([node_executable() or 'node',str(PROJECT_ROOT/'tools/benchmark/audit_qwop_run.cjs')],
            cwd=PROJECT_ROOT,capture_output=True,text=True,check=True)
        self.assertTrue(json.loads(result.stdout)['physics_unchanged'])

    def test_best_selection_uses_finite_mean_return_and_strict_improvement(self):
        metric=dict(best_criterion=RUN_BEST_CRITERION,ep_return=2.,clear_rate=0.,truncated=True)
        self.assertTrue(is_better_qwop_evaluation(metric,None))
        self.assertFalse(is_better_qwop_evaluation(metric,metric))
        self.assertTrue(is_better_qwop_evaluation(dict(metric,ep_return=3.),metric))
        for value in (math.nan,math.inf,-math.inf,None):
            self.assertFalse(is_better_qwop_evaluation(dict(metric,ep_return=value),None))
        self.assertFalse(is_better_qwop_evaluation(dict(metric,best_criterion=BEST_CRITERION),None))

    def test_four_backends_and_physics_parity_through_partial_termination(self):
        envs=[]
        try:
            for backend,mode,workers in [('node','thread',1),('embedded','thread',1),('chrome','thread',2),('chrome','process',2)]:
                envs.append(VectorQWOPEnv(3,replace(self.config,qwop_backend=backend,
                    qwop_worker_mode=mode,qwop_workers=workers),'cpu'))
            legacy=VectorQWOPEnv(3,replace(self.config,qwop_reward_mode='completion_time'),'cpu');envs.append(legacy)
            initial=envs[0].reset().clone()
            for env in envs[1:]:torch.testing.assert_close(env.reset(),initial,rtol=0,atol=0)
            falls=timeouts=0
            for t in range(65):
                outcomes=[env.step(torch.tensor([4,0,(t*7)%16])) for env in envs]
                first=outcomes[0]
                for index,result in enumerate(outcomes[1:]):
                    for key in ('obs','terminated','truncated','episode_frames','episode_distance','episode_success','episode_score'):
                        torch.testing.assert_close(getattr(first,key),getattr(result,key),rtol=1e-5,atol=1e-6)
                    if index<3:
                        torch.testing.assert_close(first.rewards,result.rewards,rtol=1e-5,atol=1e-6)
                        torch.testing.assert_close(first.episode_returns,result.episode_returns,rtol=1e-5,atol=1e-6)
                    done=first.terminated|first.truncated
                    if done.any():torch.testing.assert_close(first.final_obs[done],result.final_obs[done],rtol=1e-5,atol=1e-6)
                self.assertTrue(((first.rewards>=0)&(first.rewards<=1)).all())
                falls+=int(first.terminated.sum());timeouts+=int(first.truncated.sum())
            self.assertGreater(falls,0);self.assertGreater(timeouts,0)
        finally:
            for env in envs:env.close()

    def test_public_horizon_active_mask_and_external_timelimit(self):
        env=flashgame_rl.make_tensor_env('qwop',num_envs=2,config=replace(self.config,max_episode_steps=2))
        self.addCleanup(env.close);initial=env.reset().clone()
        env.step(torch.tensor([1,2]),active_mask=[True,False])
        result=env.step(torch.tensor([1,2]),active_mask=[True,False])
        self.assertEqual(result.terminated.tolist(),[True,False]);self.assertFalse(result.truncated.any())
        self.assertEqual(result.rewards[1],0);torch.testing.assert_close(result.obs,initial)
        self.assertFalse(torch.equal(result.final_obs[0],initial[0]))
        import gymnasium as gym
        scalar=gym.wrappers.TimeLimit(flashgame_rl.make('qwop',config=self.config),max_episode_steps=1)
        self.addCleanup(scalar.close);scalar.reset(seed=3)
        _,reward,term,trunc,_=scalar.step(0)
        self.assertFalse(term);self.assertTrue(trunc);self.assertTrue(0<=reward<=1)

    def test_five_algorithms_short_training_save_evaluation_and_resume(self):
        from training.trainers.on_policy import train
        from training.trainers.replay import train as train_replay
        from training.evaluators.qwop import evaluate_qwop
        from training.checkpoints import checkpoint_env_config
        from models.mlp import build_model
        env=replace(self.config,max_episode_steps=3,eval_max_steps=3)
        configs=[PQNConfig(hidden_size=8,num_envs=2,num_steps=4,num_minibatches=2,update_epochs=1,eval_interval=1,seed=27),
            PPOConfig(hidden_size=8,num_envs=2,num_steps=4,num_minibatches=2,update_epochs=1,eval_interval=1,seed=27),
            SACConfig(total_timesteps=16,num_envs=2,hidden_size=8,buffer_size=32,batch_size=4,learning_starts=2,target_network_frequency=2,eval_interval_frames=8),
            FastConfig(total_timesteps=16,num_envs=2,actor_hidden=16,critic_hidden=16,buffer_size=32,batch_size=4,learning_starts=2,collect_frames=4,updates_per_collect=2,eval_interval_frames=8),
            FastConfig.td3(total_timesteps=16,num_envs=2,actor_hidden=16,critic_hidden=16,buffer_size=32,batch_size=4,learning_starts=2,collect_frames=4,updates_per_collect=2,eval_interval_frames=8)]
        for config in configs:
            with self.subTest(algorithm=config.algorithm),tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
                output=Path(temp)/'run'
                if config.algorithm in ('pqn','ppo'):train(config,env,8,output,'training','cpu',baseline_episodes=1)
                else:train_replay(config,env,output,'cpu')
                self.assertTrue((output/'best.pt').exists())
                saved=torch.load(output/'final.pt',map_location='cpu',weights_only=False)
                self.assertEqual(saved['env_config']['qwop_reward_mode'],'run')
                model=build_model(saved['config']);model.load_state_dict(saved['model_state_dict'])
                evaluated=evaluate_qwop(model,checkpoint_env_config(saved))
                self.assertEqual(evaluated['best_criterion'],RUN_BEST_CRITERION)
                self.assertAlmostEqual(evaluated['ep_return'],saved['eval']['ep_return'])
                self.assertTrue(0<=evaluated['mean_step_reward']<=1)
                self.assertTrue(evaluated['terminated']);self.assertFalse(evaluated['truncated'])
                self.assertEqual(evaluated['episodes'][0]['termination_reason'],'task_timeout')
                if config.algorithm in ('pqn','ppo'):
                    metadata=json.loads((output/'config.json').read_text(encoding='utf8'))
                    self.assertEqual(metadata['reward_definition']['mode'],'run')
                    train(config,env,16,output,'training','cpu',resume=output/'final.pt',baseline_episodes=1)
                    self.assertEqual(torch.load(output/'final.pt',weights_only=False)['global_step'],16)

    def test_action_repeat_preserves_frames_and_terminal_reward_with_mask(self):
        single=flashgame_rl.make_tensor_env('qwop',num_envs=2,config=replace(self.config,max_episode_steps=3))
        repeat=flashgame_rl.make_tensor_env('qwop',num_envs=2,config=replace(self.config,max_episode_steps=3,
            qwop_action_repeat=2,qwop_repeat_discount=.99))
        self.addCleanup(single.close);self.addCleanup(repeat.close)
        single.reset();repeat.reset();actions=torch.tensor([1,2]);mask=[True,False]
        first=single.step(actions,active_mask=mask);second=single.step(actions,active_mask=mask)
        result=repeat.step(actions,active_mask=mask)
        torch.testing.assert_close(result.rewards,first.rewards+.99*second.rewards)
        torch.testing.assert_close(result.obs,second.obs)
        self.assertEqual(result.transition_frames.tolist(),[2,0])
        third=single.step(actions,active_mask=mask);last=repeat.step(actions,active_mask=mask)
        self.assertEqual(last.transition_frames.tolist(),[1,0])
        self.assertEqual(last.terminated.tolist(),[True,False])
        torch.testing.assert_close(last.rewards,third.rewards)
        torch.testing.assert_close(last.final_obs[0],third.final_obs[0])


if __name__=='__main__':unittest.main()
