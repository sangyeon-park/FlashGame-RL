from fractions import Fraction as F
import unittest

import sympy as sp

from parametric_cycle_predecessor import (phase_q, pullback_rows,
    verify_symbolic_schema, wrap_bounds)
from exact_backward_viability import Cell, predecessor_branches


class ParametricPredecessorTests(unittest.TestCase):
    def test_symbolic_identities_are_universal_not_sampled_k(self):
        report = verify_symbolic_schema()
        self.assertEqual(report['algebraic_identities_verified'], 9)
        self.assertFalse(report['true_start_infinite_survival_proven'])

    def test_integer_residue_bounds_match_independent_direct_extrema(self):
        for k in (1, 3, 29, 30, 31, 300, 150000, 10**20+17):
            for phase in (0, 42498, 42499, 42500, 179999):
                q = phase_q(k, phase)
                c = 2+q/300
                for action in (-1, 0, 1):
                    lo = (c*(-110)-160+action*q)/360
                    hi = (c*80+220+action*q)/360
                    expected = (-((-lo.numerator)//lo.denominator), hi//1)
                    self.assertEqual(wrap_bounds(k, phase, action), expected)

    def test_q1080_reproduces_four_center_strips_with_no_omitted_branches(self):
        safe = Cell.rectangle(-110, 80, -110, 80)
        branches = tuple(predecessor_branches(safe, F(1080)))
        for action in (-1, 0, 1):
            indices = sorted(m for a, m, _ in branches if a == action)
            lo, hi = wrap_bounds(3, 42499, action)
            self.assertEqual(indices, list(range(lo, hi+1)))
        self.assertEqual(wrap_bounds(3, 42499, 0), (-2, 1))

    def test_pullback_matches_actual_map_and_supports_equalities(self):
        rows = ((0, 1, 80), (0, -1, 110), (1, 0, 0), (-1, 0, 0))
        k_symbol, m_symbol = sp.symbols('k m', integer=True)
        for action in (-1, 0, 1):
            transformed = pullback_rows(rows, 0, action)
            k, m, x, y = 31, 8, F(-7,3), F(11,5)
            q = phase_q(k, 0)
            z = (2+q/300)*y-x+action*q-360*m
            for (u,v,w), (px,py,bound) in zip(rows, transformed):
                left = (px*x+py*y-bound).subs({k_symbol:k, m_symbol:m})
                self.assertEqual(sp.Rational(u*y+v*z-w), left)
        with self.assertRaises(ValueError):
            pullback_rows(((0.0, 1, 80),), 0, 0)


if __name__ == '__main__':
    unittest.main()
