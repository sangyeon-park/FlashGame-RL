import unittest

from build_backward_markov_tube import build
from certified_markov import verify_markov_certificate


class BackwardMarkovTubeTests(unittest.TestCase):
    def test_maximal_fixed_branch_tube(self):
        certificate,metrics=build(16)
        result=verify_markov_certificate(certificate)
        self.assertTrue(result['ok'],result)
        self.assertGreater(metrics['start_area_approx'],0)
        self.assertGreaterEqual(metrics['true_start_min_edge_distance_approx'],0)


if __name__=='__main__':unittest.main()
