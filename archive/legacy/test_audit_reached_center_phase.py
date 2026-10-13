"""Small exact checks for the three-branch center tube calculation."""

import unittest
from fractions import Fraction as F

from audit_reached_center_phase import safe_center_actions
from certified_center_phase_fiber import exact_center_outcomes
from certified_center_pulse_cover import bad_class_source
from exact_integer_walk import State


class ReachedCenterPhaseTests(unittest.TestCase):
    def test_three_branch_box_has_safe_corners(self):
        k = 1
        source = State(180000 * k - 502, 0, 0, 1)
        winners, stripe, denominator = safe_center_actions(source)
        self.assertEqual(winners, [-1, 0, 1])
        self.assertTrue(stripe)
        self.assertIsNotNone(denominator)
        for x in (-F(1, denominator), F(1, denominator)):
            for y in (-F(1, denominator), F(1, denominator)):
                result = exact_center_outcomes(k, (x, y))
                self.assertTrue(all(result["first_safe"].values()))
                self.assertTrue(all(result["center_safe"].values()))

    def test_bad_source_has_no_three_branch_box(self):
        k = 1
        pair = bad_class_source(k)
        denominator = pair[0].denominator
        source = State(180000 * k - 502,
                       pair[0].numerator, 0, denominator)
        winners, stripe, radius = safe_center_actions(source)
        self.assertEqual(winners, [])
        self.assertTrue(stripe)
        self.assertIsNone(radius)


if __name__ == "__main__":
    unittest.main()
