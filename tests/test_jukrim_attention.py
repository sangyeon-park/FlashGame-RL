"""Jukrim attention actor-critic: observation layout, arrow-order invariance, masking and a PPO update."""
from pathlib import Path
import re
import unittest

import torch

from configs.schema import PPOConfig
from models.jukrim import (ARROW_FEATURES, ARROW_SLOTS, LEAD_FEATURES, OBSERVATION_DIM, TAIL_FEATURES,
                           JukrimAttentionActorCritic)
from models.registry import build_model

ROOT = Path(__file__).resolve().parents[1]
ARROWS = slice(LEAD_FEATURES, LEAD_FEATURES + ARROW_SLOTS * ARROW_FEATURES)


def observations(batch=5, present=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, OBSERVATION_DIM, generator=g)
    arrows = x[:, ARROWS].reshape(batch, ARROW_SLOTS, ARROW_FEATURES)
    arrows[..., 0] = 0.
    arrows[:, :present, 0] = 1.
    arrows[:, present:, 1:] = 0.   # the game leaves absent slots at zero
    return x


def config(**changes):
    return PPOConfig(model='jukrim_attention', hidden_size=64, observation_dim=OBSERVATION_DIM, action_dim=9, **changes).to_dict()


class JukrimAttentionTests(unittest.TestCase):
    def test_layout_matches_the_game_observation(self):
        source = (ROOT/'games/jukrim/game.cjs').read_text(encoding='utf-8')
        self.assertEqual(int(re.search(r'const NEAR = (\d+);', source).group(1)), ARROW_SLOTS)
        self.assertIn('const OBSERVATION_DIM = 6 + NEAR * 6 + 2;', source)
        self.assertEqual((LEAD_FEATURES, ARROW_FEATURES, TAIL_FEATURES, OBSERVATION_DIM), (6, 6, 2, 80))
        # Slot order: present first, then relative position, speed and distance.
        self.assertIn('o[i++] = 1; o[i++] = (a.x - px) / RING; o[i++] = (a.y - py) / RING; o[i++] = a.vx / 5; '
                      'o[i++] = a.vy / 5; o[i++] = Math.min(a.d, RING) / RING;', source)

    def test_registry_builds_it_for_ppo_only(self):
        model = build_model(config())
        self.assertIsInstance(model, JukrimAttentionActorCritic)
        x = observations()
        self.assertEqual(model(x).shape, (5, 9))
        self.assertEqual(model.get_value(x).shape, (5, 1))
        action, logprob, entropy, value = model.get_action_and_value(x)
        self.assertEqual((action.shape, logprob.shape, entropy.shape, value.shape), ((5,), (5,), (5,), (5, 1)))
        logprob, entropy, value, representations = model.get_action_value_and_representations(x, action)
        self.assertEqual(representations[0].shape, (5, 64))
        self.assertTrue(torch.equal(torch.relu(representations[0]), model.forward_features(x)))
        with self.assertRaises(ValueError):
            build_model(PPOConfig(model='jukrim_attention', observation_dim=79, action_dim=9).to_dict())
        with self.assertRaises(ValueError):
            build_model(dict(config(), algorithm='pqn'))

    def test_arrow_order_does_not_matter(self):
        for layer_norm in (False, True):
            torch.manual_seed(1)
            model = build_model(config(layer_norm=layer_norm))
            x = observations()
            shuffled = x.clone()
            order = torch.randperm(ARROW_SLOTS, generator=torch.Generator().manual_seed(2))
            shuffled[:, ARROWS] = x[:, ARROWS].reshape(5, ARROW_SLOTS, ARROW_FEATURES)[:, order].reshape(5, -1)
            torch.testing.assert_close(model(shuffled), model(x), rtol=0, atol=1e-5)
            torch.testing.assert_close(model.get_value(shuffled), model.get_value(x), rtol=0, atol=1e-5)

    def test_absent_slots_are_ignored_and_no_arrows_is_finite(self):
        torch.manual_seed(3)
        model = build_model(config())
        x = observations(present=4)
        noisy = x.clone()
        arrows = noisy[:, ARROWS].reshape(5, ARROW_SLOTS, ARROW_FEATURES)
        arrows[:, 4:, 1:] = 123.   # values in slots whose present flag is 0
        self.assertTrue(torch.equal(model(noisy), model(x)))
        weights = model.attention_weights(x)
        self.assertEqual(weights.shape, (5, 4, ARROW_SLOTS + 1))
        self.assertTrue(torch.all(weights[:, :, 4:ARROW_SLOTS] == 0))
        torch.testing.assert_close(weights.sum(-1), torch.ones(5, 4))
        empty = observations(present=0)
        self.assertTrue(torch.isfinite(model(empty)).all())
        self.assertTrue(torch.all(model.attention_weights(empty)[:, :, -1] == 1))
        # A present arrow does change the output.
        moved = x.clone()
        moved[:, LEAD_FEATURES + 1] += 1.
        self.assertFalse(torch.equal(model(moved), model(x)))

    def test_ppo_update_trains_every_parameter(self):
        from algorithms.ppo import PPOAgent
        values = PPOConfig(model='jukrim_attention', hidden_size=64, observation_dim=OBSERVATION_DIM, action_dim=9,
                           num_envs=4, num_steps=8, num_minibatches=2, update_epochs=1, seed=1)
        torch.manual_seed(1)
        agent = PPOAgent(values, 'cpu')
        before = {name: p.detach().clone() for name, p in agent.model.named_parameters()}
        obs = observations(batch=4, seed=4)
        for step in range(values.num_steps):
            with torch.no_grad():
                agent.act(step, obs)
            obs = observations(batch=4, seed=5 + step)
            agent.record_outcomes(step, torch.randn(4), torch.zeros(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool), None)
        agent.learn(agent.compute_returns(obs))
        unchanged = [name for name, p in agent.model.named_parameters() if torch.equal(p, before[name])]
        self.assertEqual(unchanged, [])
        self.assertTrue(all(torch.isfinite(p).all() for p in agent.model.parameters()))


if __name__ == '__main__':
    unittest.main()
