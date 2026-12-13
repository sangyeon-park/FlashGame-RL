
from runtime.paths import PROJECT_ROOT, resource_path
import unittest

import numpy as np
import torch

from models.heads import ActorCritic
from experiments.qwop.html.search_core import PreparedPopulationActor, centered_ranks, install_actor, mirrored_gradient, noise, pack_actor, population_logits


class SearchCoreTests(unittest.TestCase):
    def test_all_failed_population_has_no_arbitrary_rank_gradient(self):
        np.testing.assert_array_equal(centered_ranks([-1] * 4), np.zeros(4))
        gradient = mirrored_gradient([11, 12], [-1, -1], [-1, -1], 17, .02)
        torch.testing.assert_close(gradient, torch.zeros(17), rtol=0, atol=0)
        np.testing.assert_allclose(centered_ranks([0, 0, 1, 1]), [-1/3, -1/3, 1/3, 1/3])

    def test_mirrored_gradient_sign_and_global_rng_preservation(self):
        torch_rng = torch.get_rng_state().clone()
        numpy_rng = np.random.get_state()
        direction = noise(123, 9)
        gradient = mirrored_gradient([123], [1], [-1], 9, .1)
        torch.testing.assert_close(gradient, direction / .2)
        torch.testing.assert_close(mirrored_gradient([123], [-1], [1], 9, .1), -gradient)
        torch.testing.assert_close(torch.get_rng_state(), torch_rng, rtol=0, atol=0)
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_rng[1])

    def test_screening_matches_independent_models_and_never_changes_source(self):
        torch.set_num_threads(1)
        model = ActorCritic(hidden_size=8, observation_dim=5, action_dim=4, layer_norm=False)
        model.eval()
        saved = {name: value.clone() for name, value in model.state_dict().items()}
        vector = pack_actor(model)
        vectors = torch.stack([vector, vector + .02 * noise(10, len(vector)), vector + .03 * noise(20, len(vector))])
        obs = torch.randn(3, 5)
        reference = ActorCritic(hidden_size=8, observation_dim=5, action_dim=4, layer_norm=False)
        reference.load_state_dict(saved)
        critic = {name: p.clone() for name, p in reference.named_parameters() if name.startswith('value_head.')}
        logits = []
        for row, observation in zip(vectors, obs):
            install_actor(reference, row)
            logits.append(reference(observation.unsqueeze(0)).detach().squeeze(0))
        actual = population_logits(model, vectors, obs)
        torch.testing.assert_close(actual, torch.stack(logits), rtol=1e-5, atol=1e-6)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, saved[name], rtol=0, atol=0)
        for name, parameter in reference.named_parameters():
            if name in critic:
                torch.testing.assert_close(parameter, critic[name], rtol=0, atol=0)
        self.assertFalse(model.training)
        self.assertFalse(actual.requires_grad)

    def test_prepared_population_owns_validated_weights(self):
        model = ActorCritic(hidden_size=8, observation_dim=5, action_dim=4, layer_norm=False)
        for count in (1, 3):
            vectors = pack_actor(model).repeat(count, 1)
            observations = torch.ones(count, 5)
            prepared = PreparedPopulationActor(model, vectors)
            expected = prepared(observations).clone()
            vectors.fill_(float('nan'))
            torch.testing.assert_close(prepared(observations), expected, rtol=0, atol=0)
            self.assertTrue(all(field.is_contiguous() and not field.requires_grad for field in prepared.fields))
            with self.assertRaises(ValueError):
                prepared(torch.full_like(observations, float('nan')))

    def test_rejects_unbounded_or_nonfinite_search_before_inference(self):
        with self.assertRaises(ValueError):
            noise(1, 500_001)
        with self.assertRaises(ValueError):
            mirrored_gradient([1] * 33, [0] * 33, [0] * 33, 10, .01)
        with self.assertRaises(ValueError):
            centered_ranks([0, np.nan])
        model = ActorCritic(hidden_size=8, observation_dim=5, action_dim=4, layer_norm=False)
        size = len(pack_actor(model))
        with self.assertRaises(ValueError):
            population_logits(model, torch.zeros(65, size), torch.zeros(65, 5))
        with self.assertRaises(ValueError):
            pack_actor(ActorCritic(hidden_size=8, observation_dim=5, action_dim=4, layer_norm=True))
