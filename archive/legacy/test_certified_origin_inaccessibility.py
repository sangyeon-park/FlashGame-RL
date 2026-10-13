"""Checks for the exact 3-adic origin obstruction certificate."""

import json
import unittest
from fractions import Fraction
from pathlib import Path

from certified_origin_inaccessibility import (
    digit_sum_base3, valuation3, verify,
)
from verify_reachability_certificate import verify as verify_dispatch


PATH = Path('measurements/infinite_survival/all_time_origin_inaccessibility.json')


class OriginInaccessibilityTests(unittest.TestCase):
    def test_all_time_certificate(self):
        certificate = json.loads(PATH.read_text(encoding='utf-8'))
        result = verify_dispatch(certificate)
        self.assertTrue(result['ok'])
        self.assertFalse(result['exact_origin_reachable'])
        self.assertFalse(result['infinite_survival_decided'])
        self.assertEqual(result['finite_checks_through_length'], 11)

    def test_product_valuation_bound_independently(self):
        m = 300501
        self.assertEqual(digit_sum_base3(m), 11)
        running = 0
        for length in range(1, 10001):
            running += valuation3(m + length)
            self.assertLessEqual(running, length - 1)
        self.assertEqual(running,
                         (10000 + digit_sum_base3(m) -
                          digit_sum_base3(m + 10000)) // 2)

    def test_wrong_model_rejected(self):
        certificate = json.loads(PATH.read_text(encoding='utf-8'))
        certificate['initial_pair'] = ['0', '0']
        self.assertFalse(verify(certificate)['ok'])
        certificate['initial_pair'] = ['-1', '0']
        certificate['D'] = 150003
        self.assertFalse(verify(certificate)['ok'])

    def test_series_ratio_matches_independent_congruence(self):
        # The omitted j>=30 terms have valuation far above 4, so this
        # exact-rational truncation checks the 3-adic ratio modulo 81.
        def normalized_series(order):
            term = Fraction(1)
            total = term
            for j in range(1, 30):
                term *= Fraction(-150000**2, j*(order+j))
                total += term
            return total

        m = 300501
        ratio = (Fraction(150000, m+1) * normalized_series(m+1) /
                 normalized_series(m))
        modulus = 81
        self.assertNotEqual(ratio.denominator % 3, 0)
        self.assertEqual(ratio.numerator * pow(ratio.denominator, -1, modulus)
                         % modulus, 69)


if __name__ == '__main__':
    unittest.main()
