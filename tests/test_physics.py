"""Actual arithmetic, rotation wrapping, and original death-order regressions."""

from runtime.paths import PROJECT_ROOT, resource_path

import math
import random
import unittest

import torch

from games.walk_the_stork.simulator.physics import normalize_rotation, transition


def scalar_transition(state, action):
    b, v, q = state
    q += .002
    if action == 0:
        v -= q
    if action == 2:
        v += q
    terminated = b < -110 or b > 80
    if terminated:
        return (b, 0., q), True
    outer = b / 3
    v += outer * q / 100
    b = math.fmod(b + v, 360.)
    if b < -180:
        b += 360
    elif b > 180:
        b -= 360
    return (b, v, q), False


class PhysicsTests(unittest.TestCase):
    def test_wrap_boundary_sign_and_unwrapped_velocity(self):
        raw = torch.tensor([180., -180., 540., -540., 721., -721.],
                           dtype=torch.float64)
        expected = torch.tensor([180., -180., 180., -180., 1., -1.],
                                dtype=torch.float64)
        torch.testing.assert_close(normalize_rotation(raw), expected, rtol=0, atol=0)
        state, terminated = transition(torch.tensor([[0., 721., 1.]],
            dtype=torch.float64), torch.tensor([1]))
        self.assertFalse(terminated.item())
        self.assertEqual(state[0, 0].item(), 1.)
        self.assertEqual(state[0, 1].item(), 721.)

    def test_death_precedes_current_integration(self):
        state = torch.tensor([[79., 10., 1.]], dtype=torch.float64)
        state, done = transition(state, torch.tensor([1]))
        self.assertFalse(done.item())
        self.assertGreater(state[0, 0].item(), 80.)
        old_angle = state[0, 0].item()
        state, done = transition(state, torch.tensor([0]))
        self.assertTrue(done.item())
        self.assertEqual(state[0, 0].item(), old_angle)
        self.assertEqual(state[0, 1].item(), 0.)

    def test_engine_probe_counterfactual(self):
        source = [-93.117684168711, -147.019019093301, 175.738000000111-.002]
        state = torch.tensor([source]*3, dtype=torch.float64)
        following, done = transition(state, torch.tensor([0, 1, 2]))
        self.assertFalse(done.any().item())
        expected = torch.tensor([-110.422421863627, 65.3155781364838,
                                 -118.946421863405], dtype=torch.float64)
        torch.testing.assert_close(following[:, 0], expected, rtol=0, atol=1e-9)
        _, done = transition(following, torch.ones(3, dtype=torch.long))
        self.assertEqual(done.tolist(), [True, False, True])

    def test_batched_matches_scalar_on_cpu_and_available_cuda(self):
        rng = random.Random(9)
        states = [(rng.uniform(-180, 180), rng.uniform(-100000, 100000),
                   rng.uniform(1, 1000)) for _ in range(1024)]
        actions = [rng.randrange(3) for _ in states]
        expected = [scalar_transition(s, a) for s, a in zip(states, actions)]
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                actual, done = transition(torch.tensor(states,
                    dtype=torch.float64, device=device),
                    torch.tensor(actions, device=device))
                torch.testing.assert_close(actual.cpu(), torch.tensor(
                    [x[0] for x in expected], dtype=torch.float64), rtol=0, atol=1e-10)
                self.assertEqual(done.cpu().tolist(), [x[1] for x in expected])


if __name__ == "__main__":
    unittest.main()
