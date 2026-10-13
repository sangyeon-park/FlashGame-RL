import unittest
from fractions import Fraction as F

from analyze_infinite_survival import angle_pair_transition
from certified_outer_reachability import (
    Grid, build_outer_certificate, possible_successor,
    verify_outer_certificate,
)


class OuterReachabilityTests(unittest.TestCase):
    def test_true_start_survives_small_horizon(self):
        certificate = build_outer_certificate(2, 10)
        result = verify_outer_certificate(certificate)
        self.assertTrue(result['ok'], result)
        self.assertFalse(result['finite_extinction_proven'])

    def test_finite_extinction_at_control_collapse(self):
        # At q=360 all actions agree modulo 360; (80,80) falls next.
        certificate = build_outer_certificate(1, 10, F(360), (80, 80))
        result = verify_outer_certificate(certificate)
        self.assertTrue(result['ok'], result)
        self.assertTrue(result['finite_extinction_proven'])
        self.assertFalse(result['true_start_finite_extinction_proven'])
        self.assertEqual(result['scope'], 'no safe sequence of this finite horizon')

    def test_omitting_a_possible_cell_is_rejected(self):
        certificate = build_outer_certificate(1, 10)
        certificate['layers'][0].remove([10, 10])
        result = verify_outer_certificate(certificate)
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'omitted_possible_cell')

    def test_terminal_layer_must_be_complete(self):
        certificate = build_outer_certificate(1, 10)
        certificate['layers'][-1].pop()
        self.assertEqual(verify_outer_certificate(certificate)['reason'],
                         'terminal_layer_incomplete')

    def test_exact_sampled_transition_is_never_lost(self):
        # A few exact points exercise the closed-cell boundary convention.
        grid = Grid(10)
        q = F(501, 500)
        for previous, current in ((F(-1), F(0)), (F(-10), F(10)),
                                  (F(80), F(80))):
            for action in (-1, 0, 1):
                following = angle_pair_transition(previous, current, q, action)
                if not -110 <= following <= 80:
                    continue
                for i in grid.containing(previous):
                    for j in grid.containing(current):
                        self.assertTrue(any(
                            possible_successor((i, j), (row, col), grid, q, action)
                            for row in grid.containing(current)
                            for col in grid.containing(following)))

    def test_float_certificate_value_rejected(self):
        certificate = build_outer_certificate(0, 10)
        certificate['q0'] = 1.002
        with self.assertRaises(ValueError):
            verify_outer_certificate(certificate)


if __name__ == '__main__':
    unittest.main()
