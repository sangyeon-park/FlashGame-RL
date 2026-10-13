"""Exact checks for the uniform positive-area center-death family."""

import json
import unittest
from fractions import Fraction as F
from pathlib import Path

from certified_resonant_dead_box import box, verify


PATH = Path('measurements/infinite_survival/all_m_two_step_dead_box.json')


class ResonantDeadBoxTests(unittest.TestCase):
    def test_symbolic_all_m_certificate(self):
        result = verify(json.loads(PATH.read_text(encoding='utf-8')))
        self.assertTrue(result['ok'])
        self.assertTrue(result['positive_area'])
        self.assertTrue(result['all_two_step_words_fail'])
        self.assertFalse(result['true_start_extinction_proven'])

    def test_exact_box_corners(self):
        for m in (1, 37):
            record = box(m)
            C = record['coefficient']
            c_previous = F(C)-F(1, 150000)
            for x in map(F, record['previous']):
                for y in map(F, record['current']):
                    self.assertTrue(-110 < x < 80 and -110 < y < 80)
                    for a in (-1, 0, 1):
                        first = c_previous*y-x-F(a, 500)
                        second = F(C)*first-y+360*m*a
                        self.assertTrue(-110 < first < 80)
                        self.assertTrue(80 < second < 250)
                        wrapped = second-360*((second+180)//360)
                        self.assertFalse(-110 <= wrapped <= 80)

    def test_invalid_box_rejected(self):
        certificate = json.loads(PATH.read_text(encoding='utf-8'))
        certificate['radius_numerator'] = 35
        self.assertFalse(verify(certificate)['ok'])


if __name__ == '__main__':
    unittest.main()
