import unittest
from dataclasses import replace

import torch

from algorithms.intrinsic import RunningMeanStd
from algorithms.ppo import PPOAgent
from configs.schema import PPOConfig


def config(**changes):
    base = PPOConfig(num_envs=4, num_steps=8, num_minibatches=2, update_epochs=2, hidden_size=32,
                     observation_dim=6, action_dim=3, intrinsic='rnd', intrinsic_coef=0.01)
    return replace(base, **changes)


def rollout(agent, generator):
    c = agent.config
    obs = torch.randn(c.num_envs, c.observation_dim, generator=generator)
    for t in range(c.num_steps):
        agent.act(t, obs)
        following = torch.randn(c.num_envs, c.observation_dim, generator=generator)
        ended = torch.tensor([t == 3, False, False, t == 5])
        final = torch.where(ended[:, None], torch.full_like(following, 9.), following)
        agent.record_outcomes(t, torch.zeros(c.num_envs), ended, torch.zeros(c.num_envs, dtype=torch.bool), final)
        obs = following
    return obs


class IntrinsicRewardTest(unittest.TestCase):
    def test_running_mean_std_matches_the_whole_batch(self):
        x = torch.randn(1000, 3, generator=torch.Generator().manual_seed(0)) * 2 + 1
        stats = RunningMeanStd(3, 'cpu')
        for part in x.split(137):
            stats.update(part)
        torch.testing.assert_close(stats.mean.float(), x.mean(0), atol=1e-3, rtol=0)
        torch.testing.assert_close(stats.std, x.std(0, correction=0), atol=1e-3, rtol=0)

    def test_config_requires_a_coefficient_exactly_with_a_bonus(self):
        with self.assertRaises(ValueError):
            config(intrinsic_coef=0.).validate()
        with self.assertRaises(ValueError):
            config(intrinsic='none').validate()
        with self.assertRaises(ValueError):
            config(intrinsic='count').validate()
        config(intrinsic='none', intrinsic_coef=0.).validate()

    def test_next_observation_is_the_final_one_where_an_episode_ended(self):
        torch.manual_seed(0)
        agent = PPOAgent(config(), 'cpu')
        last = rollout(agent, torch.Generator().manual_seed(1))
        following = agent.next_observations(last)
        self.assertTrue(torch.all(following[3, 0] == 9.) and torch.all(following[5, 3] == 9.))
        torch.testing.assert_close(following[2, 1], agent.obs_buf[3, 1])
        torch.testing.assert_close(following[-1], last)

    def test_bonus_is_added_to_the_reward_and_its_model_learns(self):
        for mode in ('rnd', 'icm', 'icm_ln'):
            with self.subTest(mode=mode):
                torch.manual_seed(0)
                agent = PPOAgent(config(intrinsic=mode, learning_rate=1e-3), 'cpu')
                last = rollout(agent, torch.Generator().manual_seed(1))
                agent.learn(agent.compute_returns(last))
                self.assertTrue(torch.all(agent.rewards_buf >= 0) and agent.rewards_buf.sum() > 0)
                obs = agent.obs_buf.reshape(-1, 6)
                actions = agent.actions_buf.flatten()
                following = agent.next_obs_buf.reshape(-1, 6)
                module, normalize = agent.intrinsic.module, agent.intrinsic.normalize
                # The training loss of each module (ICM's features move, so its bonus alone need not fall).
                with torch.no_grad():
                    before = module.loss(normalize(obs), actions, normalize(following))[0]
                for _ in range(200):
                    agent.intrinsic.update(obs, actions, following)
                with torch.no_grad():
                    after = module.loss(normalize(obs), actions, normalize(following))[0]
                self.assertLess(float(after), .5 * float(before))
                self.assertIn('intrinsic_scaled_mean', agent.last_learning_metrics)

    def test_icm_ln_features_have_unit_scale(self):
        from algorithms.intrinsic import ICM
        module = ICM(config(intrinsic='icm_ln'), layer_norm=True)
        phi = module.phi(torch.randn(16, 6) * 100)
        torch.testing.assert_close(phi.mean(1), torch.zeros(16), atol=1e-5, rtol=0)
        torch.testing.assert_close(phi.var(1, correction=0), torch.ones(16), atol=1e-3, rtol=0)

    def test_no_bonus_leaves_ppo_unchanged(self):
        agent = PPOAgent(config(intrinsic='none', intrinsic_coef=0.), 'cpu')
        self.assertIsNone(agent.intrinsic)

    def test_fancypants_encoder_builds_both_bonuses(self):
        from models.fancypants import OBSERVATION_DIM
        for mode in ('rnd', 'icm', 'icm_ln'):
            c = config(intrinsic=mode, model='fancypants_cnn', observation_dim=OBSERVATION_DIM, action_dim=18)
            from algorithms.intrinsic import IntrinsicReward
            bonus = IntrinsicReward(c, 'cpu')
            obs = torch.rand(5, OBSERVATION_DIM)
            r = bonus.rewards(obs, torch.arange(5), torch.rand(5, OBSERVATION_DIM))
            self.assertEqual(r.shape, (5,))


if __name__ == '__main__':
    unittest.main()
