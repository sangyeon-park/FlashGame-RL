"""Exact physical replay against fixed-center integer-fiber formulas."""

import unittest
from fractions import Fraction as F

from certified_center_phase_fiber import (
    center_cycle_at_source_frame, center_formula, exact_center_outcomes,
    find_dead_lifted_fiber, find_dead_physical_grid,
    lifted_pair_expressions,
)
from certified_center_pulse_cover import GOOD_LO, bad_class_source
from certified_history_residue_lift import (
    HistoryLattice, replay_from_base, restart_residues,
)
from certified_integer_fiber_cover import z3


class CenterPhaseFiberTests(unittest.TestCase):
    def test_fixed_center_formula_against_fraction_model(self):
        for k in (1, 88, GOOD_LO, 150000):
            for n in (1, 7, 150000):
                for x in (-1, 0, 1, 71):
                    for y in (-1, 0, 1, -103):
                        pair = (F(x, n), F(y, n))
                        physical = exact_center_outcomes(k, pair)
                        source, stripe, outcomes = center_formula(
                            k, n, z3.IntVal(x), z3.IntVal(y))
                        self.assertTrue(z3.is_true(z3.simplify(source)))
                        self.assertEqual(z3.is_true(z3.simplify(stripe)),
                                         physical["stripe"])
                        if physical["stripe"]:
                            self.assertTrue(all(physical["first_safe"].values()))
                            for a in (-1, 0, 1):
                                self.assertEqual(
                                    z3.is_true(z3.simplify(outcomes[a])),
                                    physical["center_safe"][a],
                                )

    def test_bad_class_constructed_source_matches_integer_formula(self):
        for k in (1, 88, GOOD_LO - 1, 150000):
            pair = bad_class_source(k)
            n = pair[0].denominator
            x = pair[0].numerator
            source, stripe, outcomes = center_formula(
                k, n, z3.IntVal(x), z3.IntVal(0))
            self.assertTrue(z3.is_true(z3.simplify(source)))
            self.assertTrue(z3.is_true(z3.simplify(stripe)))
            self.assertFalse(any(z3.is_true(z3.simplify(value))
                                 for value in outcomes.values()))

    def test_lifted_cell_query_matches_reachable_two_step_sources(self):
        for k in (1, 88):
            source_frame = 180000 * k - 502
            base_frame = source_frame - 2
            lattice = HistoryLattice.restart(base_frame, (-1, 0), 1)
            self.assertEqual(lattice.frame, source_frame)
            residues, prefixes = restart_residues(
                lattice, base_frame, (-1, 0), 1)
            self.assertEqual(len(residues), len(prefixes))
            for word in prefixes:
                scaled_pair, n = replay_from_base(
                    base_frame, (-1, 0), 1, word)
                lifted = lattice.encode(scaled_pair)
                self.assertEqual(lattice.decode(lifted), scaled_pair)
                ux, uy = z3.Ints("u v")
                x, y = lifted_pair_expressions(lattice, lifted.residue,
                                                (ux, uy))
                solver = z3.Solver()
                solver.add(ux == lifted.fiber[0], uy == lifted.fiber[1])
                solver.add(x == scaled_pair[0], y == scaled_pair[1])
                self.assertEqual(solver.check(), z3.sat)
                expected = exact_center_outcomes(
                    k, (F(scaled_pair[0], n), F(scaled_pair[1], n)))
                actual = find_dead_lifted_fiber(
                    lattice, lifted.residue, timeout_ms=5000)
                self.assertEqual(actual["status"] == "dead_fiber_found",
                                 expected["dead_in_stripe"])

    def test_frame_guard(self):
        self.assertEqual(center_cycle_at_source_frame(180000 - 502), 1)
        with self.assertRaises(ValueError):
            center_cycle_at_source_frame(180000 - 501)

    def test_coarse_physical_grid_has_real_bad_class_holes(self):
        for k in (1, 88, 150000):
            result = find_dead_physical_grid(k, 1, timeout_ms=10000)
            self.assertEqual(result["status"], "dead_grid_point_found")
            self.assertTrue(result["independently_replayed"])
        result = find_dead_physical_grid(GOOD_LO, 1, timeout_ms=10000)
        self.assertEqual(result["status"], "no_dead_grid_point")


if __name__ == "__main__":
    unittest.main()
