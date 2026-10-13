from fractions import Fraction as F
import unittest

from certified_log_horizon_counterexample import (
    H,N,ceil_log_base,certify,factorial_unit_mod3)


def independent_step(x,y,q,action):
    raw=(2+q/300)*y-x+action*q
    turns=(raw+180).numerator//((raw+180).denominator*360)
    return y,raw-360*turns


class LogHorizonCounterexampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=certify()

    def test_independent_fraction_breadth_first_complete_action_cover(self):
        # Different arithmetic library and traversal order, no width cap.
        report=self.report
        layer=[(F(report['previous']),F(report['current']))]
        counts,failures=[1],[0]
        for step in range(1,N+1):
            q=F(360)-F(N-step,500)
            next_layer=[];bad=0
            for x,y in layer:
                for action in (-1,0,1):
                    pair=independent_step(x,y,q,action)
                    if -110<=pair[1]<=80:next_layer.append(pair)
                    else:bad+=1
            layer=next_layer
            counts.append(len(layer));failures.append(bad)
        self.assertFalse(layer)
        self.assertEqual(counts,report['safe_prefix_counts_by_depth'])
        self.assertEqual(failures,report['first_failure_prefix_counts_by_depth'])
        self.assertEqual(sum(v*3**(N-i) for i,v in enumerate(failures)),3**N)

    def test_physical_past_and_future_witness_replay(self):
        report=self.report
        pair=tuple(F(x) for x in report['oldest_safe_pair'])
        for step in range(1,H+1):
            pair=independent_step(*pair,F(360)-F(N+H-step,500),0)
            self.assertTrue(all(-110<angle<80 for angle in pair))
        initial=tuple(F(report[key]) for key in ('previous','current'))
        self.assertEqual(pair,initial)
        for step,action in enumerate(report['safe_future_witness'],1):
            pair=independent_step(*pair,F(360)-F(N-step,500),action)
            self.assertTrue(-110<pair[1]<80)
        self.assertEqual(len(report['safe_future_witness']),H)

    def test_log_horizon_and_positive_area_scope(self):
        report=self.report
        self.assertEqual(16+ceil_log_base(3),H)
        self.assertEqual(ceil_log_base(150000),1)
        self.assertEqual(ceil_log_base(150001),2)
        self.assertGreater(F(report['positive_area_counterexample_box_half_width']),0)
        self.assertTrue(report['no_action_reaches_next_candidate'])
        self.assertFalse(report['true_start_trap_reachability_proven'])
        self.assertFalse(report['true_start_extinction_proven'])

    def test_necessary_arithmetic_displacements_stay_inside_bad_box(self):
        report=self.report
        arithmetic=report['necessary_arithmetic_filter_obstruction']
        self.assertEqual(arithmetic['coefficient_valuation_lower_bound'],89736)
        radius=F(report['positive_area_counterexample_box_half_width'])
        self.assertLess(F(1,3**100),radius/4)
        for name,item in zip(('previous','current'),arithmetic['dyadic_reference']):
            denominator=F(item).denominator
            self.assertEqual(denominator & (denominator-1),0)
            self.assertLess(abs(F(item)-F(report[name])),radius/4)
        self.assertTrue(arithmetic['counterexample_persists_after_smooth_denominators_and_W_mod3_filter'])
        self.assertFalse(arithmetic['actual_origin_action_history_proven'])
        self.assertTrue(arithmetic['finite_frame_denominator_exponent_bounds_checked'])
        self.assertEqual(arithmetic['displacement_denominator_power_of_3'],89740)
        selected=arithmetic['coefficient_leading_terms'][arithmetic['displaced_coordinate']]
        self.assertEqual((selected['unit_mod3']*arithmetic['displacement_numerator'])%3,2)
        for actual,bound in zip(arithmetic['displaced_point_denominator_exponent_upper_bounds'],
                                arithmetic['common_D_power_grid_exponent_bounds']):
            self.assertLessEqual(actual,bound)
        # Independently multiply stripped factors for the two large factorials.
        # Only residues are retained, never giant factorial integers.
        product=1
        targets={300501,479982,479983}
        for value in range(1,max(targets)+1):
            stripped=value
            while stripped%3==0:
                stripped//=3
            product=product*(stripped%3)%3
            if value in targets:
                self.assertEqual(product,factorial_unit_mod3(value))


if __name__ == '__main__':
    unittest.main()
