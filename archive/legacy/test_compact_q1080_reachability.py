"""Exact checks for the residue-compressed center reachability encoding."""

import unittest
from fractions import Fraction as F
from io import StringIO

from compact_q1080_reachability import (
    D, P, center_can_survive, center_safe_polygons, center_strips,
    control_residues,
    emit_transfer_block, first_step_convex_alias,
    polygon_area, possible_controls,
    residue_successors, wrapped_successors, write_center_formula,
)


class CompactReachabilityTests(unittest.TestCase):
    def test_residue_alphabet_matches_actions_and_wraps(self):
        states = ((-110,-110),(-1,0),(0,0),(80,80),
                  (F(-1,3),F(5,7)))
        for frame in (1,179500,359500,539499,539500):
            for previous,current in states:
                direct = {z for z,_,_ in wrapped_successors(
                    previous,current,frame)}
                compressed = {z for z,_ in residue_successors(
                    previous,current,frame)}
                self.assertEqual(compressed,direct,(frame,previous,current))

    def test_q1080_has_four_center_strips(self):
        strips = center_strips(1080)
        self.assertEqual(tuple(m for m,_,_ in strips),(-2,-1,0,1))
        self.assertEqual(control_residues(539500),(0,))
        self.assertEqual(possible_controls(539500),(-P,0,P,2*P))
        self.assertEqual(D,150000)
        interior_examples = {
            -2:(F(298,5),F(-109)),
            -1:(F(39),F(-60)),
            0:(F(0),F(0)),
            1:(F(-9),F(60)),
        }
        for turn,(x,y) in interior_examples.items():
            raw = F(28,5)*y-x
            self.assertTrue(center_can_survive(x,y))
            self.assertEqual([m for m,lo,hi in strips if lo < raw < hi],
                             [turn])
            self.assertNotEqual(x.denominator % 3,0)
            self.assertNotEqual(y.denominator % 3,0)
            for offset in (-F(1,3),F(1,3)):
                self.assertTrue(center_can_survive(x+offset,y))
                self.assertTrue(center_can_survive(x,y+offset))
        for frame in (1,179500,359499):
            self.assertEqual(control_residues(frame),
                             control_residues(frame+180000))
        for x in (-110,-80,-1,0,1,80):
            for y in (-110,-80,-1,0,1,80):
                direct = bool(list(wrapped_successors(
                    x,y,539500)))
                self.assertEqual(center_can_survive(x,y),direct)

    def test_exact_center_target_polygons(self):
        polygons = center_safe_polygons(1080)
        self.assertEqual(tuple(turns for turns,_ in polygons),(-2,-1,0,1))
        self.assertEqual(tuple(polygon_area(cell) for _,cell in polygons),
                         (F(280),F(45125,7),F(45125,7),F(41885,7)))
        self.assertEqual(sum(polygon_area(cell) for _,cell in polygons),
                         F(134095,7))
        for x in (-110,-80,-1,0,1,80):
            for y in (-110,-80,-1,0,1,80):
                self.assertEqual(any(cell.contains((x,y)) for _,cell in polygons),
                                 center_can_survive(x,y))

    def test_small_exact_formula_is_linear_and_targets_center(self):
        stream = StringIO()
        result = write_center_formula(stream,q0=F(179999,500),
                                      pre_steps=1,initial=(-1,0))
        source = stream.getvalue()
        self.assertEqual(result['center_q'],'360')
        self.assertEqual(result['center_turns'],[-1,0,1])
        self.assertEqual(source.count('(declare-const y_'),1)
        self.assertEqual(source.count('(declare-const u_'),1)
        self.assertIn('(mod u_1 54000000)',source)
        self.assertTrue(source.endswith('(check-sat)\n'))
        depth = 0
        for character in source:
            depth += (character == '(')-(character == ')')
            self.assertGreaterEqual(depth,0)
        self.assertEqual(depth,0)

        one_strip = StringIO()
        metadata = write_center_formula(one_strip,q0=F(179999,500),
                                        pre_steps=1,initial=(-1,0),
                                        target_turn=-1)
        self.assertEqual(metadata['center_turns'],[-1])
        self.assertEqual(metadata['center_strip_count'],1)
        target_clause = one_strip.getvalue().rsplit('(assert (or ',1)[1]
        self.assertEqual(target_clause.count('(and (<= '),1)
        with self.assertRaises(ValueError):
            write_center_formula(StringIO(),q0=F(179999,500),
                                 pre_steps=1,target_turn=-2)

    def test_first_step_convex_join_imports_unreachable_zero(self):
        result = first_step_convex_alias()
        self.assertEqual(result['lower_action_state'],['0','-1/500'])
        self.assertEqual(result['zero_action_state'],['0','1'])
        self.assertTrue(result['origin_in_convex_hull'])
        self.assertFalse(result['origin_reachable_at_first_step'])

    def test_exact_blocks_compose_on_two_angle_boundary(self):
        direct = StringIO()
        endpoint = emit_transfer_block(
            direct,start_frame=0,end_frame=3,
            start_previous='(- 1)',start_current='0')
        split = StringIO()
        middle = emit_transfer_block(
            split,start_frame=0,end_frame=1,
            start_previous='(- 1)',start_current='0')
        split_endpoint = emit_transfer_block(
            split,start_frame=1,end_frame=3,
            start_previous=middle[0],start_current=middle[1])
        self.assertEqual(endpoint,split_endpoint)
        self.assertEqual(direct.getvalue(),split.getvalue())


if __name__ == '__main__':
    unittest.main()
