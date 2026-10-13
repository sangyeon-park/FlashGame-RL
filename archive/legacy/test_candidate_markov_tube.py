import unittest
from fractions import Fraction as F

from build_candidate_markov_tube import build_from_actions, seed_from_collapse_trace
from certified_markov import verify_finite_markov_tube


class CandidateTubeTests(unittest.TestCase):
    def test_nonzero_rational_seed_has_finite_tube(self):
        certificate, metrics=build_from_actions((-1,0),F(501,500),(0,0,0))
        self.assertTrue(verify_finite_markov_tube(certificate)['ok'])
        self.assertGreater(metrics['start_area_approx'],0)

    def test_unsafe_nominal_seed_is_rejected(self):
        with self.assertRaises(ValueError):
            build_from_actions((80,80),F(360),(0,))

    def test_trace_seed_uses_previous_recorded_angle(self):
        report={'collapse_trace':{'rows':[
            {'frame':4,'state_before':[-7.,3.,1.,2.], 'action':0},
            {'frame':5,'state_before':[3.,4.,1.,2.], 'action':-1},
        ]}}
        initial,q0,actions=seed_from_collapse_trace(report,5,1)
        self.assertEqual(initial,(F(-7),F(3)))
        self.assertEqual(q0,F(505,500))
        self.assertEqual(actions,[-1])


if __name__=='__main__':
    unittest.main()
