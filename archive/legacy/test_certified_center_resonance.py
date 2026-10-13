"""Exact checks for the two-step resonant-center counterexample."""

import json
import unittest
from fractions import Fraction as F
from pathlib import Path

from certified_center_resonance import fixed_state_instance, instance, verify


PATH = Path('measurements/infinite_survival/all_m_center_resonance.json')


class CenterResonanceTests(unittest.TestCase):
    def test_symbolic_family(self):
        result = verify(json.loads(PATH.read_text(encoding='utf-8')))
        self.assertTrue(result['ok'])
        self.assertTrue(result['all_two_step_action_words_fail_from_source'])
        self.assertFalse(result['finite_extinction_of_true_start_proven'])
        self.assertIn('(-1/1200,0)', result['fixed_D_smooth_source_subfamily'])

    def test_exact_examples(self):
        for m in (1, 2, 37):
            record = instance(m)
            x = F(record['initial_pair'][0])
            self.assertTrue(-110 <= x <= 80)
            for angle in record['first_angles'].values():
                self.assertTrue(-110 <= F(angle) <= 80)
            for angle in record['center_angles'].values():
                self.assertTrue(80 < F(angle) < 180)

    def test_invalid_resonance_rejected(self):
        certificate = json.loads(PATH.read_text(encoding='utf-8'))
        certificate['k_multiplier'] = 150001
        self.assertFalse(verify(certificate)['ok'])

    def test_fixed_model_denominator_state(self):
        for r in (0, 1, 29):
            record = fixed_state_instance(r)
            self.assertEqual(record['initial_pair'], ['-1/1200', '0'])
            self.assertEqual(150000 % 1200, 0)
            for angle in record['first_angles'].values():
                self.assertTrue(-110 <= F(angle) <= 80)
            for angle in record['center_angles'].values():
                self.assertTrue(80 < F(angle) < 180)


if __name__ == '__main__':
    unittest.main()
