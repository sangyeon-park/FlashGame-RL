"""Small independent checks for the two-branch exact replay equations."""

import unittest
from fractions import Fraction as F

from certified_center_phase_fiber import exact_center_outcomes
from certified_center_pulse_cover import bad_class_source
from verify_reached_center_phase_pair import center_phase_and_winners


class VerifyReachedCenterPhasePairTests(unittest.TestCase):
    def test_integer_center_equations_match_fraction_physics(self):
        for k in (1, 88, 35415, 150000):
            for pair in ((F(0), F(0)), bad_class_source(1)):
                denominator = pair[0].denominator
                numerators = (pair[0].numerator,
                              int(pair[1] * denominator))
                phase, n, stripe, winners = center_phase_and_winners(
                    k, numerators, denominator)
                physical = exact_center_outcomes(k, pair)
                self.assertEqual(stripe, physical["stripe"])
                self.assertEqual(winners, [a for a in (-1, 0, 1)
                                           if physical["center_safe"][a]])
                self.assertTrue(0 <= phase < 360 * n)


if __name__ == "__main__":
    unittest.main()
