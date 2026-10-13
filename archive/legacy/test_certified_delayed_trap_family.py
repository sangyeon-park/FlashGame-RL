import itertools
from fractions import Fraction as F
import unittest

import gmpy2

from certified_delayed_trap_family import D, backward_error_rows, instance, resonance_depth, uniform_proof


def next_angle(previous,current,q,action):
    # Full impulses and actual coefficient, independent of reduced-error proof.
    raw = (2+q/300)*current-previous+action*q
    return raw-360*((raw+180)//360)


class DelayedTrapTests(unittest.TestCase):
    def test_uniform_bounds_and_scope(self):
        report = uniform_proof()
        self.assertTrue(report['every_N_action_word_fails_at_or_before_last_step'])
        self.assertEqual(report['candidate_history_and_future_H_invariance_refuted_for_H'],
                         'EVERY fixed finite integer H>=1')
        self.assertFalse(report['true_start_extinction_proven'])
        self.assertFalse(report['true_start_trap_reachability_proven'])
        self.assertEqual(report['minimum_final_bad_arc_margin'],'479/1000')
        with self.assertRaises(ValueError):
            instance(0)

    def test_complete_small_action_trees_with_actual_full_impulses(self):
        for n in (2,4,6):
            trap = instance(n)
            states = [(gmpy2.mpq(0),trap.current)]
            for j in range(1,n+1):
                q = gmpy2.mpq(360*trap.cycle_k)-gmpy2.mpq(n-j,500)
                successors = [(current,next_angle(previous,current,q,action))
                              for previous,current in states for action in (-1,0,1)]
                if j < n:
                    self.assertTrue(all(-110 <= angle <= 80 for _,angle in successors))
                else:
                    self.assertEqual(len(successors),3**n)
                    self.assertTrue(all(not -110 <= angle <= 80 for _,angle in successors))
                states = successors

    def test_robust_box_corners_have_safe_history_and_delayed_failure(self):
        n = 4
        for multiplier in (1,3):
            trap = instance(n,multiplier)
            for dx,dy in itertools.product((-trap.radius,trap.radius),repeat=2):
                previous,current = dx,trap.current+dy
                for step in range(n-1):
                    q = gmpy2.mpq(360*trap.cycle_k)-gmpy2.mpq(n+step,500)
                    older = (2+q/300)*previous-current
                    self.assertTrue(-110 < older < 80)
                    previous,current = older,previous
                for word in itertools.product((-1,0,1),repeat=n):
                    previous,current = dx,trap.current+dy
                    for j,action in enumerate(word,1):
                        q = gmpy2.mpq(360*trap.cycle_k)-gmpy2.mpq(n-j,500)
                        previous,current = current,next_angle(previous,current,q,action)
                        self.assertEqual(-110 <= current <= 80,j < n)

    def test_error_recurrence_and_resonance_divisibility_are_exact(self):
        n = 12
        trap = instance(n,2)
        nominal_previous,nominal_current = gmpy2.mpq(0),trap.current
        previous,current = nominal_previous,nominal_current
        error_previous,error_current = gmpy2.mpq(0),gmpy2.mpq(0)
        L = trap.center_coefficient+gmpy2.mpq(2,5)
        for j in range(1,n+1):
            action = (-1,0,1)[j%3]
            q = gmpy2.mpq(360*trap.cycle_k)-gmpy2.mpq(n-j,500)
            nominal_next = (2+q/300)*nominal_current-nominal_previous
            error_next = (-gmpy2.mpq(2,5)-gmpy2.mpq(n-j,D))*error_current \
                         -error_previous-gmpy2.mpq(action*(n-j),500)
            self.assertEqual((L*error_current/360).denominator,1)
            actual = next_angle(previous,current,q,action)
            representative = nominal_next+error_next
            expected = representative-360*((representative+180)//360)
            self.assertEqual(actual,expected)
            previous,current = current,actual
            nominal_previous,nominal_current = nominal_current,nominal_next
            error_previous,error_current = error_current,error_next

    def test_recent_cone_rows_against_independent_forward_errors(self):
        n = 40
        errors = [gmpy2.mpq(0),gmpy2.mpq(0)]
        actions = {n-s:(-1,0,1)[s%3] for s in range(n)}
        for j in range(1,n+1):
            errors.append((-gmpy2.mpq(2,5)-gmpy2.mpq(n-j,D))*errors[-1]
                          -errors[-2]-gmpy2.mpq(actions[j]*(n-j),500))
        E,V = errors[-1],errors[-2]
        rows = backward_error_rows()
        for r,(a,b,forcing) in enumerate(rows):
            predicted = gmpy2.mpq(a.numerator,a.denominator)*E \
                        +gmpy2.mpq(b.numerator,b.denominator)*V
            for s,weight in forcing.items():
                predicted += gmpy2.mpq(weight.numerator,weight.denominator)*actions[n-s]
            self.assertEqual(predicted,errors[-1-r])

    def test_arbitrary_horizon_examples_preserve_nominal_history_and_hit_trap(self):
        for n in (16,40):
            trap = instance(n)
            for dx,dy in itertools.product((-trap.radius,trap.radius),repeat=2):
                previous,current = dx,trap.current+dy
                for step in range(n-1):
                    q = gmpy2.mpq(360*trap.cycle_k)-gmpy2.mpq(n+step,500)
                    previous,current = (2+q/300)*previous-current,previous
                    self.assertTrue(-110 < previous < 80)
                previous,current = dx,trap.current+dy
                for j in range(1,n+1):
                    q = gmpy2.mpq(360*trap.cycle_k)-gmpy2.mpq(n-j,500)
                    previous,current = current,next_angle(previous,current,q,0)
                    self.assertEqual(-110 <= current <= 80,j < n)

    def test_growth_bound_retains_phase_drift_even_when_N_exceeds_D(self):
        for n in (1,16,D+1,10**30):
            coefficient_lower = F(180000*n*n)-F(2,5)
            B = coefficient_lower-1-F(n,D)
            self.assertGreater(B,179998*n*n)
            history_denominator = B-(n-1)*(2+F(n,D))
            self.assertGreater(history_denominator,179995*n*n)
            self.assertLess(F(165,179995*n*n),F(1,100))

    def test_resonance_depth_grows_with_constructed_delay(self):
        self.assertEqual(resonance_depth(84),0)
        for n in (1,16,40):
            self.assertEqual(resonance_depth(D**n-2),n)
            self.assertEqual(resonance_depth(D**n*7-2),n)
            self.assertEqual(resonance_depth(D**n*D**3-2),n+3)


if __name__ == '__main__':
    unittest.main()
