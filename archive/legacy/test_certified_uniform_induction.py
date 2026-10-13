import copy
import unittest

from certified_uniform_induction import verify_uniform_induction


def zero_certificate():
    zero={'num':['0'],'den':['1']}
    return dict(kind='exact_uniform_box_induction_v1',t0=0,
        cells=[dict(previous_lo=copy.deepcopy(zero),
                    previous_hi=copy.deepcopy(zero),
                    current_lo=copy.deepcopy(zero),
                    current_hi=copy.deepcopy(zero))],
        edges=[dict(source=0,target=0,action=0,turns=['0'])])


class UniformInductionTests(unittest.TestCase):
    def test_known_zero_orbit_is_proved_without_start_reachability(self):
        result=verify_uniform_induction(zero_certificate())
        self.assertTrue(result['ok'])
        self.assertTrue(result['all_time_invariant_family'])
        self.assertFalse(result['true_start_infinite_survival_proven'])

    def test_wrong_action_breaks_all_time_edge(self):
        certificate=zero_certificate()
        certificate['edges'][0]['action']=1
        self.assertEqual(verify_uniform_induction(certificate)['reason'],
                         'edge_not_inductive')

    def test_missing_cell_action_is_rejected(self):
        certificate=zero_certificate();certificate['edges']=[]
        self.assertEqual(verify_uniform_induction(certificate)['reason'],
                         'cell_without_action')

    def test_float_coefficient_is_rejected(self):
        certificate=zero_certificate()
        certificate['cells'][0]['previous_lo']['num']=[0.0]
        with self.assertRaises(ValueError):verify_uniform_induction(certificate)

    def test_uncertified_denominator_is_rejected(self):
        certificate=zero_certificate()
        certificate['cells'][0]['previous_lo']['den']=['1','-1']
        with self.assertRaises(ValueError):verify_uniform_induction(certificate)


if __name__=='__main__':unittest.main()
