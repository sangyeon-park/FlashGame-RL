"""Check two-action generators and the audited restart projection."""

import json
import unittest
from pathlib import Path

from certified_history_residue_lift import D, HistoryLattice, T
from certified_restart_residue_growth import (
    first_two_residues, report, restart_action_generators,
)


AUDITED = Path(
    "measurements/infinite_survival/audited_history_lift_restart_15977000.json"
)


def unchecked_two_step(base_frame, base_pair, actions):
    x, y, denominator = base_pair[0], base_pair[1], 1
    for elapsed, action in enumerate(actions, 1):
        q = 500 + base_frame + elapsed
        following_denominator = D * denominator
        raw = (2 * D + q) * y - D * x + action * 300 * q * denominator
        turns = (raw + 180 * following_denominator) // (360 * following_denominator)
        x, y = D * y, raw - 360 * following_denominator * turns
        denominator = following_denominator
    return x, y


class RestartResidueGrowthTests(unittest.TestCase):
    def test_endpoint_independent_generators_against_full_integer_physics(self):
        for base_frame in (0, 179496, 15977000):
            g1, g2 = restart_action_generators(base_frame)
            for base_pair in ((-1, 0), (7, -13)):
                lattice = HistoryLattice.restart(base_frame, base_pair, 1)
                reached = set()
                for first in (-1, 0, 1):
                    for second in (-1, 0, 1):
                        pair = unchecked_two_step(
                            base_frame, base_pair, (first, second))
                        residue = lattice.encode(pair).residue
                        expected = ((first * g1[0] + second * g2[0]) % T,
                                    (first * g1[1] + second * g2[1]) % T)
                        self.assertEqual(residue, expected)
                        reached.add(residue)
                self.assertEqual(reached, first_two_residues(base_frame))

    def test_audited_restart_refutes_162_as_general_restart_bound(self):
        audited = json.loads(AUDITED.read_text(encoding="utf-8"))
        result = report(audited, 100)
        self.assertEqual(result["certified_frame"], 15977000)
        self.assertEqual(result["audited_safe_two_action_residues"], 1)
        self.assertEqual(result["first_local_count_exceeding_162"], 6)
        self.assertEqual(result["all_action_count_at_step_6"], 324)
        self.assertEqual(result["audited_safe_prefix_relaxed_max"], 108)
        self.assertFalse(result["all_future_induction_proven"])


if __name__ == "__main__":
    unittest.main()
