import unittest
from fractions import Fraction as F

from analyze_infinite_survival import angle_pair_transition
from certified_viability import (Box,Interval,UniformGrid,raw_next_interval,
    wrapped_segments,successor_boxes,safe_box,backward_finite_horizon,
    frozen_invariant)


class CertifiedViabilityTests(unittest.TestCase):
    def test_point_box_matches_exact_pair_map(self):
        for previous,current,q,action in ((F(-1),F(0),F(501,500),-1),
                                          (F(79),F(-13),F(360),0),
                                          (F(-109),F(77),F(1441,2),1)):
            box=Box(Interval(previous,previous),Interval(current,current))
            result=successor_boxes(box,q,action)
            self.assertEqual(len(result),1)
            expected=angle_pair_transition(previous,current,q,action)
            self.assertEqual(result[0].current,Interval(expected,expected))

    def test_bilinear_hull_contains_all_corners(self):
        box=Box(Interval(F(-3),F(7)),Interval(F(-5),F(11)))
        q=Interval(F(10),F(13));hull=raw_next_interval(box,q,1)
        for previous in (box.previous.lo,box.previous.hi):
            for current in (box.current.lo,box.current.hi):
                for scale in (q.lo,q.hi):
                    value=(2+scale/300)*current-previous+scale
                    self.assertLessEqual(hull.lo,value)
                    self.assertLessEqual(value,hull.hi)

    def test_wrap_split_and_full_circle(self):
        self.assertEqual(wrapped_segments(Interval(F(170),F(190))),
                         (Interval(F(170),F(180)),Interval(F(-180),F(-170))))
        self.assertEqual(wrapped_segments(Interval(F(-500),F(0))),
                         (Interval(F(-180),F(180)),))

    def test_grid_requires_exact_partition(self):
        self.assertEqual(UniformGrid(F(5)).size,38)
        with self.assertRaises(ValueError):UniformGrid(F(3))

    def test_finite_zero_horizon_is_full_grid(self):
        result=backward_finite_horizon(F(501,500),0,F(10))
        self.assertEqual(len(result['viable']),19*19)

    def test_frozen_solver_returns_a_checked_fixed_point(self):
        result=frozen_invariant(F(90),F(10),100)
        self.assertTrue(result['converged'])
        self.assertGreater(len(result['viable']),0)
        grid=result['grid'];viable=result['viable']
        for (i,j),action in result['policy'].items():
            self.assertIn((i,j),viable)
            self.assertIn(action,(-1,0,1))
            self.assertTrue(all(safe_box(item)
                for item in successor_boxes(grid.box(i,j),F(90),action)))


if __name__=='__main__':unittest.main()
