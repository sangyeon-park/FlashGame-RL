import unittest
from fractions import Fraction as F

from certified_center_history_strip import (
    center_frame, center_turn_from_scaled_pair,
    center_predecessor_rows, satisfies_rows,
)
from certified_center_pulse_cover import update, safe
from certified_history_residue_lift import (
    HistoryLattice, replay_from_base, LiftedState,
)


class CenterHistoryStripTests(unittest.TestCase):
    def test_parametric_integer_fiber_guard(self):
        for k in (1, 88, 150000):
            base_frame = center_frame(k)-3
            lattice = HistoryLattice.restart(base_frame, (-1, 0), 1)
            self.assertEqual(lattice.frame, center_frame(k)-1)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    try:
                        pair, denominator = replay_from_base(
                            base_frame, (-1, 0), 1, (a, b))
                    except ValueError:
                        continue
                    self.assertEqual(denominator, lattice.denominator)
                    state = lattice.encode(pair)
                    self.assertEqual(lattice.decode(state), pair)
                    # Test nearby *integer-fiber* points, including points
                    # that are not physically reachable from this restart.
                    for dx in (-2, 0, 2):
                        for dy in (-2, 0, 2):
                            z = (state.fiber[0]+dx, state.fiber[1]+dy)
                            pair_z = lattice.decode(LiftedState(state.residue, z))
                            x, y = (F(value, denominator) for value in pair_z)
                            turn = center_turn_from_scaled_pair(
                                pair_z, denominator, k)
                            rows = center_predecessor_rows(
                                lattice, state.residue, k, turn)
                            predicted = satisfies_rows(z, rows)
                            actual = safe((x, y)) and safe(
                                update((x, y), center_frame(k), 0))
                            self.assertEqual(predicted, actual)
                            if actual:
                                for other in (turn-1, turn+1):
                                    self.assertFalse(satisfies_rows(
                                        z, center_predecessor_rows(
                                            lattice, state.residue, k, other)))

    def test_reject_wrong_frame(self):
        lattice = HistoryLattice.restart(0, (-1, 0), 1)
        with self.assertRaises(ValueError):
            center_predecessor_rows(lattice, (0, 0), 1, 0)


if __name__ == "__main__":
    unittest.main()
