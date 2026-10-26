"""Court shaping uses physical post-action coordinates and excludes terminals."""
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


class CourtPenaltyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def config(self, **changes):
        values=dict(opponent='duckll13',learner_side='right',
            duckll_sampling='fixed_env_uniform',random_ball_x=True,
            eval_learner_side='right',eval_batch_profiles=True,
            own_court_penalty=.01,max_rally_frames=8,eval_max_steps=3)
        values.update(changes)
        return PikachuConfig(**values)

    def test_invalid_cost_and_unsupported_opponent(self):
        for cost in (-.01,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):self.config(own_court_penalty=cost).validate()
        with self.assertRaises(ValueError):self.config(opponent='builtin').validate()

    def test_both_courts_center_and_terminal_rewards_and_returns(self):
        cfg=self.config(learner_side='alternate')
        env=make_tensor_env(cfg.game,8,config=cfg,seed=4,autoreset=False)
        try:
            env.reset(seed=4)
            np.testing.assert_array_equal(env.sides,np.arange(8)%2)
            raw=env.raw_observations.copy()
            raw[:,26]=[215,217,216,216,217,215,215,217]
            def response(winners=None):
                return dict(observations=raw.tolist(),matches=[dict(done=winners is not None,
                    winner=-1 if winners is None else winners[i],timeout=winners is not None and winners[i]<0,
                    frames=1 if winners is None else 2) for i in range(8)])
            with mock.patch.object(env.runtime,'call',return_value=response()):
                first=env.step(torch.zeros(8,dtype=torch.long))
            cost=torch.tensor([-.01,-.01,0,0,0,0,-.01,-.01])
            torch.testing.assert_close(first.rewards,cost)
            winners=[0,1,1,0,-1,-1,1,0]
            with mock.patch.object(env.runtime,'call',return_value=response(winners)):
                terminal=env.step(torch.zeros(8,dtype=torch.long))
            expected=torch.tensor([1,1,-1,-1,-1,-1,-1,-1],dtype=torch.float32)
            torch.testing.assert_close(terminal.rewards,expected,rtol=0,atol=0)
            torch.testing.assert_close(terminal.episode_returns,expected+cost)
            self.assertTrue(terminal.terminated.all())
            stats=env.training_metadata()['reward_statistics']
            self.assertEqual(stats['own_court_nonterminal_frames'],4)
            self.assertEqual(stats['nonterminal_frames'],8)
            self.assertAlmostEqual(stats['court_penalty_sum'],-.04)
            env.reset(seed=4)
            np.testing.assert_array_equal(env.episode_return,0.)
        finally:env.close()

    def test_real_physics_unchanged_and_returns_survive_autoreset(self):
        cfg=self.config(max_rally_frames=2)
        baseline=self.config(max_rally_frames=2,own_court_penalty=0.)
        env=make_tensor_env(cfg.game,16,config=cfg,seed=4)
        control=make_tensor_env(cfg.game,16,config=baseline,seed=4)
        try:
            torch.testing.assert_close(env.reset(seed=4),control.reset(seed=4),rtol=0,atol=0)
            actions=torch.arange(16)%18
            for _ in range(4):
                first=env.step(actions);other=control.step(actions)
                torch.testing.assert_close(first.obs,other.obs,rtol=0,atol=0)
                own=env.raw_observations[:,26]>216
                torch.testing.assert_close(first.rewards,torch.from_numpy(np.where(own,-.01,0.).astype(np.float32)))
                second=env.step(actions);other2=control.step(actions)
                self.assertTrue(second.terminated.all())
                torch.testing.assert_close(second.rewards,other2.rewards,rtol=0,atol=0)
                torch.testing.assert_close(second.episode_returns,first.rewards+second.rewards)
                torch.testing.assert_close(second.obs,other2.obs,rtol=0,atol=0)
                np.testing.assert_array_equal(env.episode_return,0.)
        finally:env.close();control.close()

    def test_shaped_ppo_update_checkpoint_and_unshaped_match_evaluation(self):
        from training.extensions import train
        from models.registry import build_model
        cfg=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,
            hidden_size=16,num_envs=4,num_steps=8,num_minibatches=2,update_epochs=2,
            learning_rate=1e-4,gamma=.99,gae_lambda=.95,seed=4,eval_interval=1)
        torch.manual_seed(4)
        initial=build_model(cfg.to_dict()).state_dict()
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'train'
            with contextlib.redirect_stdout(io.StringIO()):
                result=train(cfg,self.config(),64,output)
            checkpoint=torch.load(output/'final.pt',weights_only=False)
            self.assertEqual(checkpoint['env_config']['own_court_penalty'],.01)
            self.assertTrue(any(not torch.equal(v,initial[k]) for k,v in checkpoint['model_state_dict'].items()))
            self.assertTrue(all(torch.isfinite(v).all() for v in checkpoint['model_state_dict'].values()))
            self.assertTrue(checkpoint['optimizer_state_dict']['state'])
            stats=result['environment_training']['reward_statistics']
            self.assertLess(stats['court_penalty_sum'],0)
            self.assertEqual(stats['frames'],64)
            self.assertEqual(result['final_eval']['matches'],26)
            self.assertEqual(result['final_eval']['by_side']['left']['matches'],0)
            self.assertTrue(all(row['ep_return'] in (-1.,1.) for row in result['final_eval']['episodes']))


if __name__=='__main__':unittest.main()
