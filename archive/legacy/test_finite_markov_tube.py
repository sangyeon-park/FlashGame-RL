import unittest

from build_finite_markov_tube import build
from certified_markov import verify_markov_certificate


class FiniteMarkovTubeTests(unittest.TestCase):
    def test_exact_true_start_tube(self):
        certificate=build(16,40)
        result=verify_markov_certificate(certificate)
        self.assertTrue(result['ok'],result)
        self.assertEqual(result['edges'],16)
        self.assertEqual(len(certificate['cells']),17)


if __name__=='__main__':unittest.main()
