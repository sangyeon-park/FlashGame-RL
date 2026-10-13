"""Local algebra checks for the phase-pair search helper."""

import unittest
from types import SimpleNamespace

import gmpy2

from exact_integer_walk import State
from search_reached_center_phase_pair import approximate_phase, exact_phase


class ReachedCenterPhasePairTests(unittest.TestCase):
    def test_mpfr_phase_agrees_with_integer_phase_at_small_sources(self):
        for k in (1, 88, 35415):
            frame = 180000 * k - 502
            for x, y in ((0, 0), (-1, 0), (7, -13)):
                state = State(frame, x, y, 1)
                node = SimpleNamespace(previous=gmpy2.mpfr(x),
                                       current=gmpy2.mpfr(y))
                with gmpy2.context(precision=512):
                    estimate, stripe = approximate_phase(node, k)
                if stripe:
                    exact, denominator = exact_phase(state)
                    self.assertAlmostEqual(estimate, exact / denominator,
                                           places=8)

    def test_exact_phase_rejects_wrong_frame(self):
        with self.assertRaises(ValueError):
            exact_phase(State(180000 - 501, 0, 0, 1))


if __name__ == "__main__":
    unittest.main()
