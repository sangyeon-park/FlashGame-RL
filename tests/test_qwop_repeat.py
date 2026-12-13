"""Repeat termination boundaries, discounted micro-rewards and physical budgets."""

from runtime.paths import PROJECT_ROOT, resource_path
import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from configs.schema import EnvConfig, PPOConfig
from algorithms.ppo import PPOAgent
from envs.qwop.html.env import VectorQWOPEnv
from envs.qwop.html.tasks import RepeatQWOPEnv
from training.trainers.on_policy import train

# Repeat tests deliberately exercise the legacy discounted progress reward.
CONFIG=replace(EnvConfig(**json.loads((resource_path('RL/qwop_env.json')).read_text())),qwop_reward_mode='progress')


class RepeatTests(unittest.TestCase):
    def test_two_frames_match_manual_chrome_and_stop_at_truncation(self):
        cfg=replace(CONFIG,qwop_workers=2,max_episode_steps=3,qwop_repeat_discount=.99)
        reference=VectorQWOPEnv(17,replace(cfg,qwop_action_repeat=1),'cpu')
        repeated=VectorQWOPEnv(17,replace(cfg,qwop_action_repeat=2),'cpu')
        self.addCleanup(reference.close);self.addCleanup(repeated.close)
        self.assertTrue(torch.equal(reference.reset(),repeated.reset()))
        rng=np.random.default_rng(13);short=0
        for _ in range(50):
            actions=torch.from_numpy(rng.integers(0,16,17))
            first=reference.step(actions)
            active=~(first.terminated|first.truncated)
            second=reference.step(actions,active_mask=active)
            actual=repeated.step(actions)
            self.assertTrue(torch.equal(actual.obs,second.obs))
            self.assertTrue(torch.equal(actual.episode_frames,second.episode_frames))
            self.assertTrue(torch.equal(actual.episode_returns,second.episode_returns))
            self.assertTrue(torch.equal(actual.truncated,second.truncated))
            self.assertTrue(torch.equal(actual.rewards,first.rewards+.99*torch.where(active,second.rewards,0.)))
            self.assertTrue(torch.equal(actual.transition_frames,1+active.long()))
            if actual.final_obs is not None:
                self.assertTrue(torch.equal(actual.final_obs,second.final_obs))
            short+=int((actual.transition_frames==1).sum())
        self.assertGreater(short,0)

    def test_first_frame_terminal_does_not_advance_reset_episode(self):
        for mode in ('thread','process'):
            env=VectorQWOPEnv(4,replace(CONFIG,qwop_worker_mode=mode,qwop_workers=2,
                qwop_action_repeat=2,max_episode_steps=None),'cpu')
            self.addCleanup(env.close);initial=env.reset();found=False
            # Shift the known action-4 fall at frame 48 onto the FIRST repeated
            # frame, instead of only testing second-frame termination.
            env.env.step(torch.tensor([4,0,8,2]))
            for _ in range(70):
                result=env.step(torch.tensor([4,0,8,2]))
                ended=result.terminated & (result.transition_frames==1)
                if ended.any():
                    self.assertTrue(torch.equal(result.obs[ended],initial[ended]));found=True;break
            self.assertTrue(found)

    def test_gae_uses_actual_duration_and_terminal_truncation(self):
        cfg=replace(PPOConfig(),num_envs=2,num_steps=1,num_minibatches=1,hidden_size=8,
                    gamma=.5,gae_lambda=1.)
        agent=PPOAgent(cfg,'cpu')
        agent.model.get_value=lambda obs:torch.ones((2,1))*8
        agent.values_buf[0].fill_(1)
        agent.record_outcomes(0,torch.tensor([2.,3.]),torch.tensor([False,False]),
            torch.tensor([False,True]),torch.zeros((2,3)),torch.tensor([2,1]))
        advantages,returns=agent.compute_returns(torch.zeros((2,3)))
        torch.testing.assert_close(returns,torch.tensor([[4.,7.]]))
        torch.testing.assert_close(advantages,torch.tensor([[3.,6.]]))

    def test_physical_budget_continues_after_short_terminal_repeats(self):
        cfg=replace(PPOConfig(),num_envs=2,num_steps=2,num_minibatches=1,hidden_size=8,
                    observation_dim=288,action_dim=16,eval_interval=1,plasticity_interval=1)
        env=replace(CONFIG,qwop_workers=2,qwop_action_repeat=2,max_episode_steps=3,eval_max_steps=3)
        def no_learning(agent,targets):
            agent.last_learning_metrics={}
            return 0.,0.
        with tempfile.TemporaryDirectory() as folder, \
             mock.patch.object(PPOAgent,'learn',no_learning),contextlib.redirect_stdout(io.StringIO()):
            result=train(cfg,env,16,Path(folder)/'run','calibration','cpu',baseline_episodes=1,
                         timestep_unit='frames',evaluation_frame_interval=8)
        self.assertEqual(result['state'],'completed')
        self.assertEqual(result['total_timesteps'],16)
        self.assertEqual(result['global_step'],18)
        self.assertEqual(result['physical_frames'],18)
        self.assertEqual(result['decision_steps'],12)
        self.assertEqual(result['iteration'],3)


if __name__=='__main__':
    unittest.main()
