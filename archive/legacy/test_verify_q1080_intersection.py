import unittest
from fractions import Fraction as F

from compact_q1080_reachability import wrapped_successors
from verify_q1080_intersection import classify_center_endpoint


class CenterEndpointClassificationTests(unittest.TestCase):
    def test_all_four_strips_and_every_center_action(self):
        examples = {
            -2:(F(298,5),F(-109)),
            -1:(F(39),F(-60)),
            0:(F(0),F(0)),
            1:(F(-9),F(60)),
        }
        for turn,(x,y) in examples.items():
            for following,action,_ in wrapped_successors(x,y,539500):
                N = 5
                result = classify_center_endpoint(
                    int(y*N),int(following*N),N,action)
                self.assertEqual(result['turn'],turn)
                self.assertEqual(F(result['previous_numerator'],
                                   result['denominator']),x)
                self.assertEqual(F(result['current_numerator'],
                                   result['denominator']),y)
                self.assertGreater(result['lower_margin'],0)
                self.assertGreater(result['upper_margin'],0)


if __name__ == '__main__':
    unittest.main()
