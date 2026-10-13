from fractions import Fraction as F
import unittest

from certified_dead_box_history_filter import family_box, verify
from certified_markov import ConvexPolygon, preimage_on_branch


class DeadBoxHistoryFilterTests(unittest.TestCase):
    def test_all_m_bounds_exclude_old_box_without_deciding_survival(self):
        report = verify()
        self.assertTrue(report['original_dead_box_is_unreachable_from_any_safe_history'])
        self.assertFalse(report['infinite_survival_proven'])
        self.assertFalse(report['true_start_extinction_proven'])

    def test_old_box_has_no_safe_preimage_under_candidate_wraps(self):
        for m in (1, 37):
            record = family_box(m, 150, 34)
            target = ConvexPolygon.rectangle(*record['previous'], *record['current'])
            q = 360*record['k']-F(1,250)
            for action in (-1,0,1):
                for turn_offset in (-1,0,1):
                    self.assertIsNone(preimage_on_branch(target, q, action,
                        action*record['k']+turn_offset))

    def test_new_dead_box_has_safe_predecessors_but_is_still_dead(self):
        for m in (1, 37, 10**12):
            record = family_box(m, 90, 4)
            C, k = record['C'], record['k']
            target = ConvexPolygon.rectangle(*record['previous'], *record['current'])
            for action in (-1,0,1):
                preimage = preimage_on_branch(target, 360*k-F(1,250), action, action*k)
                self.assertIsNotNone(preimage)
                for previous, current in preimage.vertices:
                    following = (F(C)-F(1,75000))*current-previous-F(action,250)
                    self.assertTrue(record['current'][0] <= following <= record['current'][1])
                    self.assertTrue(-110 <= previous <= 80)
            for x in record['previous']:
                for y in record['current']:
                    for first_action in (-1,0,1):
                        z = (F(C)-F(1,150000))*y-x-F(first_action,500)
                        for second_action in (-1,0,1):
                            raw = C*z-y+second_action*360*k
                            wrapped = raw-360*((raw+180)//360)
                            self.assertFalse(-110 <= wrapped <= 80)


if __name__ == '__main__':
    unittest.main()
