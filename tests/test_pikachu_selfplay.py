"""Paired rewards, action mapping, separate GAE streams and real PPO updates."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import flashgame_rl
from algorithms.ppo import PPOAgent
from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from envs.pikachu_volleyball.state import actions_to_world


class SelfPlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def env(self, streams=4, **kwargs):
        return flashgame_rl.make_tensor_env('pikachu-volleyball',streams,
            config=PikachuConfig(opponent='current_selfplay',**kwargs),seed=7)

    def test_timeout_penalizes_both_and_resets_pairs_preserving_final_observations(self):
        env = self.env(max_rally_frames=1)
        try:
            obs = env.reset(seed=7)
            self.assertEqual(tuple(obs.shape),(4,36))
            torch.testing.assert_close(obs[:,-1],torch.tensor([-1.,1.,-1.,1.]))
            out = env.step(torch.zeros(4,dtype=torch.long))
            torch.testing.assert_close(out.rewards,-torch.ones(4))
            self.assertTrue(out.terminated.all())
            self.assertTrue(out.task_timeouts.all())
            self.assertFalse(out.truncated.any())
            self.assertFalse(torch.equal(out.obs,out.final_obs))
            torch.testing.assert_close(out.obs[:,-1],obs[:,-1])
            self.assertEqual(env.training_metadata()['physical_worlds'],2)
        finally: env.close()

    def test_paired_scoring_and_horizontal_actions_for_both_players(self):
        env = self.env(streams=6)
        try:
            env.reset(seed=8)
            call = env.worlds.runtime.call
            sent = []
            def controlled(**message):
                result = call(**message)
                if message['op'] == 'step':
                    sent.extend(message['actions'])
                    result['events'] = [
                        dict(landed=True,timeout=False,winner=0,frames=1),
                        dict(landed=True,timeout=False,winner=1,frames=1),
                        dict(landed=False,timeout=True,winner=-1,frames=1800)]
                return result
            with mock.patch.object(env.worlds.runtime,'call',side_effect=controlled):
                out = env.step(torch.full((6,),3,dtype=torch.long))
            self.assertEqual(sent,[[3,4],[3,4],[3,4]])
            torch.testing.assert_close(out.rewards,torch.tensor([1.,-1.,-1.,1.,-1.,-1.]))
            self.assertEqual(out.episode_success.tolist(),[True,False,False,True,False,False])
            self.assertTrue(out.terminated.all())
            self.assertEqual(out.task_timeouts.tolist(),[False,False,False,False,True,True])
        finally: env.close()

    def test_gae_propagates_outcomes_only_within_each_player_stream(self):
        config = PPOConfig(observation_dim=36,action_dim=18,hidden_size=8,
                           num_envs=4,num_steps=2,num_minibatches=2,update_epochs=1)
        agent = PPOAgent(config,'cpu')
        agent.values_buf.zero_()
        agent.rewards_buf[0].zero_()
        agent.rewards_buf[1] = torch.tensor([1.,-1.,-1.,-1.])
        agent.terminated_buf[0].fill_(False)
        agent.terminated_buf[1].fill_(True)
        advantage,returns = agent.compute_returns(torch.zeros(4,36))
        expected = torch.stack([config.gamma*config.gae_lambda*agent.rewards_buf[1],
                                agent.rewards_buf[1]])
        torch.testing.assert_close(returns,expected)
        agent.rewards_buf[1,0] = 2.
        _,changed = agent.compute_returns(torch.zeros(4,36))
        torch.testing.assert_close(changed[:,1:],returns[:,1:])
        self.assertGreater(changed[0,0],returns[0,0])

    def test_real_current_policy_rollout_checkpoint_and_evaluation(self):
        from training.extensions import train
        config = PPOConfig(observation_dim=36,action_dim=18,hidden_size=16,
                           num_envs=4,num_steps=8,num_minibatches=2,update_epochs=1,eval_interval=1)
        env_config = PikachuConfig(opponent='current_selfplay',max_rally_frames=12,
                                  eval_opponent='builtin',eval_max_steps=12,eval_episodes=1)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'selfplay'
            result = train(config,env_config,64,output)
            saved = torch.load(output/'final.pt',weights_only=False)
            self.assertEqual(saved['env_config']['opponent'],'current_selfplay')
            self.assertEqual(result['environment_training']['learner_streams'],4)
            self.assertEqual(result['environment_training']['physical_worlds'],2)
            self.assertEqual(result['global_step'],64)
            self.assertEqual(len(result['final_eval']['by_side_serve']),4)

    def test_stream_count_must_be_even(self):
        with self.assertRaisesRegex(ValueError,'even number'):
            self.env(streams=3)


if __name__ == '__main__': unittest.main()
