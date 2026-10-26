"""Global time cost on nonterminal frames; terminal rewards remain +/-1."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from envs.registry import make_tensor_env


class FramePenaltyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def config(self,**changes):
        values=dict(opponent='duckll13',learner_side='right',eval_learner_side='right',
            duckll_sampling='eval_elimination',random_ball_x=True,frame_penalty=.01,
            own_court_penalty=0.,max_rally_frames=2,eval_max_steps=3,eval_batch_profiles=True)
        values.update(changes)
        return PikachuConfig(**values)

    def test_configuration_prevents_double_cost_and_invalid_values(self):
        for changes in (dict(own_court_penalty=.01),dict(frame_penalty=-.01),
                dict(frame_penalty=float('nan')),dict(frame_penalty=float('inf')),
                dict(frame_penalty=True),dict(opponent='random',duckll_sampling='uniform')):
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.config(**changes).validate()

    def test_cost_on_both_courts_and_center_but_not_win_loss_or_timeout(self):
        cfg=self.config()
        env=make_tensor_env(cfg.game,4,config=cfg,seed=7,autoreset=False)
        try:
            env.reset(seed=7)
            raw=env.raw_observations.copy();raw[:,26]=[20,216,217,432]
            def response(done):
                return dict(observations=raw.tolist(),matches=[dict(done=done,frames=2 if done else 1,
                    winner=[1,0,-1,1][i] if done else -1,timeout=done and i==2) for i in range(4)])
            with mock.patch.object(env.runtime,'call',return_value=response(False)):
                first=env.step(torch.zeros(4,dtype=torch.long))
            torch.testing.assert_close(first.rewards,torch.full((4,),-.01))
            with mock.patch.object(env.runtime,'call',return_value=response(True)):
                terminal=env.step(torch.zeros(4,dtype=torch.long))
            expected=torch.tensor([1.,-1.,-1.,1.])
            torch.testing.assert_close(terminal.rewards,expected,rtol=0,atol=0)
            torch.testing.assert_close(terminal.episode_returns,expected-.01)
            stats=env.training_metadata()['reward_statistics']
            self.assertEqual(stats['nonterminal_frames'],4)
            self.assertAlmostEqual(stats['frame_penalty_sum'],-.04)
            self.assertEqual(stats['court_penalty_sum'],0.)
        finally:env.close()

    def test_physics_and_autoreset_match_no_cost_control(self):
        cfg=self.config();control_cfg=self.config(frame_penalty=0.)
        env=make_tensor_env(cfg.game,16,config=cfg,seed=7)
        control=make_tensor_env(cfg.game,16,config=control_cfg,seed=7)
        try:
            torch.testing.assert_close(env.reset(seed=7),control.reset(seed=7),rtol=0,atol=0)
            actions=torch.arange(16)%18
            for _ in range(3):
                a=env.step(actions);b=control.step(actions)
                torch.testing.assert_close(a.obs,b.obs,rtol=0,atol=0)
                torch.testing.assert_close(a.rewards,torch.full((16,),-.01))
                a2=env.step(actions);b2=control.step(actions)
                self.assertTrue(a2.terminated.all())
                torch.testing.assert_close(a2.rewards,b2.rewards,rtol=0,atol=0)
                torch.testing.assert_close(a2.episode_returns,b2.episode_returns-.01)
                torch.testing.assert_close(a2.obs,b2.obs,rtol=0,atol=0)
                np.testing.assert_array_equal(env.episode_return,0.)
        finally:env.close();control.close()

    def test_actual_ppo_checkpoint_and_unshaped_evaluation(self):
        from training.extensions import train
        cfg=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,
            hidden_size=16,num_envs=4,num_steps=8,num_minibatches=2,update_epochs=2,
            learning_rate=1e-4,gamma=.99,gae_lambda=.95,seed=7,eval_interval=1)
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'train'
            with contextlib.redirect_stdout(io.StringIO()):result=train(cfg,self.config(),64,output)
            c=torch.load(output/'final.pt',weights_only=False)
            self.assertEqual(c['env_config']['own_court_penalty'],0.)
            self.assertEqual(c['env_config']['frame_penalty'],.01)
            self.assertTrue(all(torch.isfinite(v).all() for v in c['model_state_dict'].values()))
            self.assertTrue(c['optimizer_state_dict']['state'])
            stats=result['environment_training']['reward_statistics']
            self.assertAlmostEqual(stats['frame_penalty_sum'],-.32)
            self.assertEqual(stats['court_penalty_sum'],0.)
            self.assertTrue(all(r['ep_return'] in (-1.,1.) for r in result['final_eval']['episodes']))
            self.assertTrue((output/'sampling_history.jsonl').exists())


if __name__=='__main__':unittest.main()
