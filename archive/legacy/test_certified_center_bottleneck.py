import unittest
from fractions import Fraction as F

from certified_center_bottleneck import (
    center_coefficient, center_fiber_width_limit,
    center_square_radius_limit, center_vertical_band, first_full_band,
    full_band_turns, minimum_full_band_count,
    center_shear, center_inverse,
    center_phase, maximum_circular_gap,
    phase_ensemble_covers_every_safe_arc,
    possible_center_turns,
)
from certified_center_pulse_cover import update


class CenterBottleneckTests(unittest.TestCase):
    def test_all_k_symbolic_bound_and_sharpness(self):
        for k in (1, 2, 88, 150000, 150001, 10**12):
            c = center_coefficient(k)
            self.assertEqual(center_fiber_width_limit(k), 190 / c)
            self.assertEqual(center_square_radius_limit(k), 95 / c)
            self.assertLessEqual(center_fiber_width_limit(k), F(190))
            for x in (F(-110), F(-79, 3), F(0), F(80)):
                turn, (lo, hi) = first_full_band(x, k)
                self.assertIn(turn, full_band_turns(x, k))
                self.assertGreaterEqual(len(full_band_turns(x, k)),
                                        minimum_full_band_count(k))
                for y in (F(-110), F(0), F(80)):
                    raw = c*y-x
                    self.assertIn((raw+180)//360, possible_center_turns(k))
                self.assertEqual((lo, hi), center_vertical_band(x, k, turn))
                self.assertLessEqual(F(-110), lo)
                self.assertLessEqual(hi, F(80))
                self.assertEqual(hi - lo, 190 / c)
                for y in (lo, (lo + hi) / 2, hi):
                    u, v = center_shear(x, y, k, turn)
                    self.assertEqual((x, y), center_inverse(u, v, k, turn))
                    self.assertEqual(u, y)
                    self.assertLessEqual(F(-110), v)
                    self.assertLessEqual(v, F(80))
                    outcomes = [update((x, y), 180000*k-500, a)
                                for a in (-1, 0, 1)]
                    self.assertEqual(outcomes[0], outcomes[1])
                    self.assertEqual(outcomes[1], outcomes[2])
                    self.assertLessEqual(F(-110), outcomes[0][1])
                    self.assertLessEqual(outcomes[0][1], F(80))

    def test_neighboring_bands_have_unsafe_gap(self):
        for k in (1, 88, 10**12):
            x = F(17, 2)
            turn, (_, hi) = first_full_band(x, k)
            next_lo, _ = center_vertical_band(x, k, turn+1)
            self.assertEqual(next_lo-hi, 170/center_coefficient(k))

    def test_phase_ensemble_gap_criterion(self):
        self.assertEqual(maximum_circular_gap([F(0), F(170)]), F(190))
        self.assertTrue(phase_ensemble_covers_every_safe_arc([0, 170]))
        self.assertFalse(phase_ensemble_covers_every_safe_arc([0, 169]))
        self.assertTrue(phase_ensemble_covers_every_safe_arc([0, 120, 240]))
        for k in (1, 88, 150000):
            x, y = F(-17), F(23, 2)
            self.assertEqual(center_phase(x, y, k),
                             (center_coefficient(k)*y-x) % 360)


if __name__ == "__main__":
    unittest.main()
