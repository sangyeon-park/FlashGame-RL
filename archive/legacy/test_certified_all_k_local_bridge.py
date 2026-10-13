import unittest

from certified_all_k_local_bridge import verify_all_k_local_bridge


class AllKLocalBridgeTests(unittest.TestCase):
    def test_symbolic_nine_step_bridge_for_every_k(self):
        certificate=dict(kind='exact_all_k_zero_bridge_v1',k0=1,
                         half_frames=4,supnorm_bound=['4','2'])
        result=verify_all_k_local_bridge(certificate)
        self.assertTrue(result['ok'],result)
        self.assertTrue(result['all_k_local_bridge_proven'])
        self.assertFalse(result['true_start_reachability_proven'])
        self.assertFalse(result['full_q_cycle_bridge_proven'])

    def test_too_small_growth_bound_is_rejected(self):
        certificate=dict(kind='exact_all_k_zero_bridge_v1',k0=1,
                         half_frames=4,supnorm_bound=['1'])
        self.assertEqual(verify_all_k_local_bridge(certificate)['reason'],
                         'unproved_step')


if __name__=='__main__':unittest.main()
