import unittest

from certified_full_gap_bridge import verify
from verify_reachability_certificate import verify as dispatch_verify


GOOD = dict(kind='exact_all_k_full_gap_zero_bridge_v1', k0=1,
            hard_steps=85000, easy_steps=95000,
            growth_slope=2, growth_intercept=4,
            entrance_exponent=85000)


class FullGapBridgeTests(unittest.TestCase):
    def test_all_k_gap_and_volume_obstruction(self):
        result = verify(GOOD)
        self.assertTrue(result['ok'])
        self.assertTrue(result['all_k_hard_gap_crossing_proven'])
        self.assertFalse(result['full_cycle_induction_proven'])
        self.assertEqual(dispatch_verify(GOOD)['certificate_type'],
                         'all_k_full_gap_zero_bridge')

    def test_insufficient_growth_bound_is_rejected(self):
        bad = dict(GOOD, growth_slope=1)
        self.assertEqual(verify(bad)['reason'], 'growth_bound_not_uniform')

    def test_shortened_gap_is_rejected(self):
        bad = dict(GOOD, hard_steps=84999)
        self.assertEqual(verify(bad)['reason'], 'invalid_phase_or_exponent')


if __name__ == '__main__':
    unittest.main()
