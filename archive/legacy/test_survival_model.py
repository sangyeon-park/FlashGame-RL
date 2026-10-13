import unittest

from survival_model import StorkState, step
from survival_policy import BeamSearchPolicy, FractionalCancellationPolicy


class ExtractedPhysicsTests(unittest.TestCase):
    def test_transition_order(self):
        state = StorkState()
        next_state = step(state, -1)
        self.assertEqual(next_state.input_scale, 1.002)
        self.assertAlmostEqual(next_state.angular_velocity, -0.002)
        self.assertAlmostEqual(next_state.body_rotation, -0.002)

    def test_fall_threshold_is_checked_before_integration(self):
        state = StorkState(body_rotation=80.1, angular_velocity=5.0)
        fallen = step(state, -1)
        self.assertFalse(fallen.alive)
        self.assertEqual(fallen.body_rotation, 80.1)
        self.assertEqual(fallen.angular_velocity, 0.0)

    def test_fractional_cancellation_survives_at_least_ten_minutes(self):
        state = StorkState()
        policy = FractionalCancellationPolicy()
        for _ in range(18_000):
            state = step(state, policy.act(state))
            self.assertTrue(state.alive)
        self.assertEqual(state.elapsed_seconds, 18_000 / 30.0)

    def test_beam_search_survives_longer_than_fractional_policy(self):
        state = StorkState()
        policy = BeamSearchPolicy()
        for _ in range(30_000):
            state = step(state, policy.act(state))
            self.assertTrue(state.alive)


if __name__ == "__main__":
    unittest.main()
