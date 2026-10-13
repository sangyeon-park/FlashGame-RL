import unittest
from fractions import Fraction as F

from build_branching_markov_tube import build
from certified_markov import verify_markov_certificate


class BranchingMarkovTubeTests(unittest.TestCase):
    def test_exact_branching_tube(self):
        certificate,metrics=build(5,32)
        result=verify_markov_certificate(certificate)
        self.assertTrue(result['ok'],result)
        self.assertTrue(metrics['true_start_certified'])
        self.assertEqual(len(certificate['layer_sizes']),6)

    def test_control_collapse_local_tube(self):
        certificate,metrics=build(3,16,F(360)-F(1,500),(F(0),F(0)))
        result=verify_markov_certificate(certificate)
        self.assertTrue(result['ok'],result)
        self.assertTrue(metrics['true_start_certified'])


if __name__=='__main__':unittest.main()
