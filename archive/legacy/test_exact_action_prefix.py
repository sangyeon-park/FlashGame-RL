import unittest

from audit_exact_action_prefix import verify_exact_action_prefix
from extend_exact_action_prefix import build


class ExactActionPrefixTests(unittest.TestCase):
    def test_true_start_prefix_and_tampered_endpoint(self):
        certificate=dict(kind='exact_true_start_action_prefix_v1',
            q0='501/500',initial_pair=['-1','0'],horizon=1,
            actions=[-1],final_pair=['0','-1/500'])
        self.assertTrue(verify_exact_action_prefix(certificate)['ok'])
        certificate['final_pair']=['0','0']
        self.assertEqual(verify_exact_action_prefix(certificate)['reason'],
                         'wrong_final_pair')

    def test_unsafe_action_rejected(self):
        certificate=dict(kind='exact_true_start_action_prefix_v1',
            q0='501/500',initial_pair=['-1','0'],horizon=1,
            actions=[2],final_pair=['0','0'])
        self.assertEqual(verify_exact_action_prefix(certificate)['reason'],
                         'invalid_actions_or_horizon')

    def test_hex_endpoint_for_extended_prefix(self):
        source=dict(kind='exact_true_start_action_prefix_v1',
            q0='501/500',initial_pair=['-1','0'],horizon=1,
            actions=[-1],final_pair=['0','-1/500'])
        extended=build(source,1,-1,5)
        self.assertTrue(verify_exact_action_prefix(extended)['ok'])
        extended['final_pair_hex'][1]['numerator']='0'
        self.assertEqual(verify_exact_action_prefix(extended)['reason'],
                         'wrong_final_pair_hex')


if __name__=='__main__':unittest.main()
