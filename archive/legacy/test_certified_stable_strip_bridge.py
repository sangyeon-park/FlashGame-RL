"""Meaningful checks of the symbolic stable-strip proof and recurrence."""

import json
import unittest
from fractions import Fraction as F
from pathlib import Path

from certified_stable_strip_bridge import verify


CERTIFICATE = Path('measurements/infinite_survival/all_k_stable_strip_bridge.json')


class StableStripBridgeTests(unittest.TestCase):
    def test_all_k_symbolic_bridge(self):
        result = verify(json.loads(CERTIFICATE.read_text(encoding='utf-8')))
        self.assertTrue(result['ok'])
        self.assertTrue(result['all_k_hard_gap_crossing_proven'])
        self.assertTrue(result['no_wrap_zero_action_endpoint_criterion_proven'])
        self.assertTrue(result['prescribed_action_endpoint_tube_principle_proven'])
        self.assertFalse(result['full_cycle_induction_proven'])

    def test_bad_growth_bound_rejected(self):
        certificate = json.loads(CERTIFICATE.read_text(encoding='utf-8'))
        certificate['growth_slope'] = 1
        self.assertFalse(verify(certificate)['ok'])

    def test_backwards_stable_line_exact_small_gap(self):
        k, steps = 2, 12
        weight = {steps: F(0), steps-1: F(1)}
        for j in range(steps, 0, -1):
            q = F(360*k-85) + F(j, 500)
            coefficient = 2 + q/300
            weight[j-2] = coefficient*weight[j-1]-weight[j]
        self.assertTrue(all(weight[j-1] > weight[j] >= 0
                            for j in range(steps+1)))
        start_y = F(1, k+2)
        ratio = weight[-1]/weight[0]
        previous, current = ratio*start_y, start_y
        self.assertTrue(-110 <= previous <= 80)
        for j in range(1, steps+1):
            q = F(360*k-85) + F(j, 500)
            following = (2+q/300)*current-previous
            self.assertEqual(following, weight[j]/weight[0]*start_y)
            self.assertTrue(-110 <= following <= 80)
            previous, current = current, following
        self.assertEqual(current, 0)

    def test_endpoint_maximum_principle_exact_small_gap(self):
        k, steps = 1, 14
        coefficient = lambda j: 2 + (F(360*k-85)+F(j, 500))/300
        a = {-1: F(0), 0: F(1)}
        b = {-1: F(-1), 0: F(0)}
        for j in range(1, steps+1):
            a[j] = coefficient(j)*a[j-1]-a[j-2]
            b[j] = coefficient(j)*b[j-1]-b[j-2]
        for endpoint in (-110, F(-1), F(0), F(1), 80):
            y = F(1, 4)
            x = (a[steps]*y-endpoint)/b[steps]
            self.assertTrue(-110 <= x <= 80)
            previous, current = x, y
            for j in range(1, steps+1):
                following = coefficient(j)*current-previous
                self.assertTrue(-110 <= following <= 80)
                previous, current = current, following
            self.assertEqual(current, endpoint)

    def test_endpoint_tube_with_prescribed_wrap_and_actions(self):
        q1, q2 = F(360-85)+F(1, 500), F(360-85)+F(2, 500)
        c1, c2 = 2+q1/300, 2+q2/300
        nominal_first = q1-360
        nominal_second = c2*nominal_first+q2
        self.assertTrue(-110 < nominal_first < 80)
        self.assertTrue(-110 < nominal_second < 80)
        mu = F(1, 100)
        delta_previous, delta_current = mu/c2, F(0)
        first_raw = c1*delta_current-delta_previous+q1
        self.assertTrue(180 < first_raw < 540)
        actual_first = first_raw-360
        second_raw = c2*actual_first-delta_current+q2
        self.assertTrue(-180 < second_raw < 180)
        self.assertEqual(second_raw-nominal_second, -mu)
        self.assertTrue(-110 <= actual_first <= 80)
        self.assertTrue(-110 <= second_raw <= 80)


if __name__ == '__main__':
    unittest.main()
