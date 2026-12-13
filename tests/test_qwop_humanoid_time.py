import math
import tempfile
from dataclasses import replace
from pathlib import Path
import unittest
import torch
from envs.registry import resolve_config
from envs.qwop.html.env import VectorQWOPEnv, RUN_BEST_CRITERION
from training.evaluators.qwop import evaluate_qwop


class HumanoidTimeTests(unittest.TestCase):
    def test_alias_validation_and_checkpoint_defaults(self):
        base=resolve_config('qwop',task='humanoid')
        self.assertEqual(base.qwop_reward_mode,'run')
        self.assertNotIn('qwop_humanoid_time_cost',base.to_dict())
        timed=resolve_config('qwop',task='humanoid+time')
        self.assertTrue(timed.finite_qwop_task)
        self.assertFalse(timed.completion_time_objective)
        self.assertEqual(timed.qwop_run_reward_definition['frame_reward_range'],[-.06,.94])
        self.assertEqual(timed.to_dict()['qwop_humanoid_time_cost'],.06)
        from training.checkpoints import checkpoint_env_config
        saved=dict(timed.to_dict(),qwop_humanoid_time_cost=.01)
        self.assertEqual(checkpoint_env_config({'env_config':saved,'config':{'observation_dim':253}}).qwop_humanoid_time_cost,.01)
        for value in (-.1,math.inf,math.nan,True):
            with self.assertRaises(ValueError):replace(timed,qwop_humanoid_time_cost=value).validate()

    def test_backends_physics_rewards_terminal_and_active_mask(self):
        torch.set_num_threads(1)
        config=resolve_config('qwop',task='humanoid',max_episode_steps=8,eval_max_steps=8)
        for backend,workers,mode in [('node',1,'thread'),('embedded',1,'thread'),('chrome',1,'thread'),('chrome',2,'process')]:
            with self.subTest(backend=backend,workers=workers):
                c=replace(config,qwop_backend=backend,qwop_workers=workers,qwop_worker_mode=mode)
                a=VectorQWOPEnv(2,c,'cpu')
                b=VectorQWOPEnv(2,replace(c,qwop_reward_mode='humanoid+time'),'cpu')
                try:
                    torch.testing.assert_close(a.reset(),b.reset(),rtol=0,atol=0)
                    for step in range(10):
                        mask=torch.tensor([True,step%2==0]) if backend=='chrome' else torch.ones(2,dtype=torch.bool)
                        action=torch.tensor([4,(step*7)%16])
                        x=a.step(action,active_mask=mask) if backend=='chrome' else a.step(action)
                        y=b.step(action,active_mask=mask) if backend=='chrome' else b.step(action)
                        for name in ('obs','terminated','truncated','episode_frames','episode_distance','episode_success'):
                            torch.testing.assert_close(getattr(x,name),getattr(y,name),rtol=0,atol=0)
                        torch.testing.assert_close((x.rewards-y.rewards)[mask],torch.full((int(mask.sum()),),.06),atol=1e-6,rtol=0)
                        done=x.terminated|x.truncated
                        if done.any():
                            torch.testing.assert_close(x.final_obs[done],y.final_obs[done],rtol=0,atol=0)
                            torch.testing.assert_close(x.episode_returns[done]-y.episode_returns[done],
                                .06*x.episode_frames[done].float(),atol=2e-5,rtol=0)
                finally:a.close();b.close()

    def test_training_save_evaluate_resume(self):
        from configs.schema import PPOConfig
        from models.registry import build_model
        from training.trainers.on_policy import train
        import contextlib,io
        torch.set_num_threads(1)
        config=PPOConfig(hidden_size=8,num_envs=2,num_steps=4,num_minibatches=2,update_epochs=1,
            eval_interval=1,layer_norm=True)
        env=resolve_config('qwop',task='humanoid+time',qwop_backend='embedded',qwop_workers=1,
            qwop_worker_mode='thread',max_episode_steps=3,eval_max_steps=3,qwop_humanoid_time_cost=.01)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(temp)/'run'
            train(config,env,8,output,'training','cpu',baseline_episodes=1)
            checkpoint=torch.load(output/'final.pt',weights_only=False)
            self.assertEqual(checkpoint['env_config']['qwop_reward_mode'],'humanoid+time')
            self.assertEqual(checkpoint['env_config']['qwop_humanoid_time_cost'],.01)
            self.assertEqual(checkpoint['eval']['best_criterion'],RUN_BEST_CRITERION)
            model=build_model(checkpoint['config']);model.load_state_dict(checkpoint['model_state_dict'])
            self.assertEqual(evaluate_qwop(model,env)['episodes'],checkpoint['eval']['episodes'])
            train(config,env,16,output,'training','cpu',resume=output/'final.pt',baseline_episodes=1)
