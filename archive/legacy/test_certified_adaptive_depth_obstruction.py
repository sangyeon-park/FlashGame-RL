import unittest

from certified_adaptive_depth_obstruction import (
    CENTER_PHASE, D, PERIOD, construction, depth, proof_report)


class AdaptiveDepthTests(unittest.TestCase):
    def test_signed_composite_divisibility(self):
        self.assertEqual(depth(-D**4*7), 4)
        self.assertEqual(depth(D**3*2), 3)
        self.assertEqual(depth(3**20), 0)
        with self.assertRaises(ValueError):
            depth(0)

    def test_depth_jump_at_next_cycle_entry(self):
        report = construction((1,2),16,1)
        witness = report['first_failed_cover']
        self.assertEqual(witness['previous_cycle_offset'],1)
        self.assertEqual(witness['previous_phase'],PERIOD-1)
        self.assertEqual(witness['next_cycle_offset'],0)
        self.assertEqual(witness['next_phase'],0)
        self.assertEqual(witness['universally_fatal_remaining_steps'],CENTER_PHASE+1)
        self.assertGreaterEqual(witness['next_horizon'],report['trap_horizon'])

    def test_constant_window_fails_inside_cycle(self):
        report = construction((2,),50000,0)
        witness = report['first_failed_cover']
        self.assertEqual(witness['previous_cycle_offset'],witness['next_cycle_offset'])
        self.assertEqual(witness['previous_horizon'],50000)
        self.assertEqual(witness['universally_fatal_remaining_steps'],50001)

    def test_first_failed_cover_and_safe_history_for_multiple_signatures(self):
        for shifts,c,b in [((0,1,2,17),10**12,3),
                           (tuple(range(20)),1200,7), ((D+2,),16,1)]:
            report = construction(shifts,c,b)
            r,n = report['source_cycle_offset'],report['trap_horizon']
            self.assertEqual(n,PERIOD*r)
            for s in shifts:
                self.assertEqual(depth(s-2-r),report['source_depth_signature'][str(s)])
            witness = report['first_failed_cover']
            remaining = witness['universally_fatal_remaining_steps']
            self.assertLess(witness['previous_horizon'],remaining)
            self.assertGreaterEqual(witness['next_horizon'],remaining-1)
            self.assertGreaterEqual(witness['available_safe_zero_past_steps'],witness['previous_horizon'])
            # Independently inspect the small preceding cycle range when practical.
            if r < 100:
                for u in range(r,witness['previous_cycle_offset'],-1):
                    h=c+b*max(n if s-2-u==0 else depth(s-2-u) for s in shifts)
                    minimum_remaining=PERIOD*u+CENTER_PHASE-(PERIOD-1)
                    self.assertLess(h,minimum_remaining)

    def test_symbolic_log_magnitude_scope(self):
        report=proof_report()
        self.assertTrue(report['invariant_cover_refuted'])
        self.assertFalse(report['true_start_infinite_survival_proven'])
        self.assertFalse(report['true_start_extinction_proven'])
        for example in report['examples']:
            self.assertEqual(example['magnitude_ceil_log_at_source'],example['trap_horizon'])
            self.assertTrue(example['horizon_16_plus_ceil_log_excludes_this_trap'])
        # The logarithmic identity uses D^(N-1)>r, checked at smaller
        # independent integers without instantiating astronomical trap points.
        for r in (1,3,12):
            n=3*r
            self.assertLess(D**(n-1),D**n-r)
            self.assertLess(D**n-r,D**n)


if __name__ == '__main__':
    unittest.main()
