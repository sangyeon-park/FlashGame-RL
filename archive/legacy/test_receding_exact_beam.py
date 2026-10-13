import unittest

from audit_exact_action_prefix import verify_exact_action_prefix_integer
from exact_integer_walk import State
from receding_exact_beam import extend
from search_exact_collapse_continuation import (
    beam_propose, beam_propose_mpfr, gmpy2,
)


class RecedingExactBeamTests(unittest.TestCase):
    def test_direct_state_proposals_match_serialized_endpoint(self):
        state = State()
        source = dict(horizon=0, final_pair_hex=state.endpoint())
        for proposer in (beam_propose, beam_propose_mpfr):
            if proposer is beam_propose_mpfr and gmpy2 is None:
                continue
            serialized = proposer(source,[[]],12,80,'margin',32)
            direct = proposer(state,[[]],12,80,'margin',32)
            self.assertEqual([(length,actions) for length,_,actions in direct],
                             [(length,actions) for length,_,actions in serialized])

    def test_numeric_lookahead_is_checked_by_exact_replay(self):
        source = dict(kind='exact_true_start_action_prefix_v1',
                      horizon=0, q0='501/500', initial_pair=['-1', '0'],
                      actions=[], final_pair_hex=State().endpoint())
        certificate, report = extend(source, 30, 12, 6, 64, 80,
                                     'margin', None, 0)
        self.assertTrue(report['reached_target'])
        self.assertEqual(certificate['horizon'], 30)
        self.assertTrue(verify_exact_action_prefix_integer(certificate)['ok'])

    @unittest.skipIf(gmpy2 is None, 'optional GMP proposal backend unavailable')
    def test_mpfr_proposals_are_exactly_replayed(self):
        source = dict(kind='exact_true_start_action_prefix_v1',
                      horizon=0, q0='501/500', initial_pair=['-1', '0'],
                      actions=[], final_pair_hex=State().endpoint())
        certificate, report = extend(source, 30, 12, 6, 64, 80,
                                     'margin', None, 0, mpfr=True)
        self.assertTrue(report['reached_target'])
        self.assertTrue(verify_exact_action_prefix_integer(certificate)['ok'])


if __name__ == '__main__':
    unittest.main()
