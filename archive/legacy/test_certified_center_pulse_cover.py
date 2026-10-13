"""Independent exact-physics checks for the conditional pulse cover."""

import unittest
from fractions import Fraction as F

from certified_center_pulse_cover import (
    D, GOOD_HI, GOOD_LO, bad_class_phase_windows, bad_class_source,
    dead_phase_width,
    pulse_differences, separated_phase_pair_guarantees_survival,
    pulse_stripe_winner,
    safe, universal_circle_cover, update, verify_two_step_all_k, wrap,
)


class CenterPulseCoverTests(unittest.TestCase):
    def test_all_k_residue_arithmetic(self):
        report = verify_two_step_all_k()
        self.assertEqual(report["good_residue_class_count"], 79167)
        self.assertFalse(report["all_future_induction_proven"])
        for k in (1, GOOD_LO - 1, GOOD_LO, GOOD_HI, GOOD_HI + 1, D,
                  D + GOOD_LO, 10**9 * D + GOOD_HI):
            self.assertEqual(
                universal_circle_cover(pulse_differences(k, 2)[2]),
                GOOD_LO <= k % D <= GOOD_HI,
            )
        integer_good = [k for k in range(1, D + 1)
                        if 85 * 2500 <= (-(6 * k + 10)) % (360 * 2500)
                        <= 275 * 2500]
        self.assertEqual(integer_good, list(range(GOOD_LO, GOOD_HI + 1)))

    def test_two_step_model_coverage(self):
        for k in (GOOD_LO, GOOD_HI, D + GOOD_LO, 10**6 * D + GOOD_HI):
            for x in (F(-1), F(0), F(1), F(17, 19)):
                for y in (F(-1), F(0), F(1), F(-13, 17)):
                    source = (x, y)
                    first = update(source, 180000 * k - 501, 0)
                    if not -110 + F(1, 500) <= first[1] <= 80 - F(1, 500):
                        continue
                    witness = pulse_stripe_winner(source, k, 2)
                    self.assertIsNotNone(witness)
                    self.assertTrue(safe(witness[1]))
                    self.assertIn(witness[0], (-1, 0, 1))

    def test_intermediate_perturbations_equal_recurrence(self):
        for k, horizon in ((88, 4), (120, 3), (GOOD_LO, 2)):
            source = (F(0), F(0))
            differences = pulse_differences(k, horizon)
            frame = 180000 * k - 500 - horizon + 1
            nominal = source
            plus = source
            minus = source
            for j in range(1, horizon):
                nominal = update(nominal, frame + j - 1, 0)
                plus = update(plus, frame + j - 1, 1 if j == 1 else 0)
                minus = update(minus, frame + j - 1, -1 if j == 1 else 0)
                self.assertEqual(plus[1] - nominal[1], differences[j])
                self.assertEqual(minus[1] - nominal[1], -differences[j])
            self.assertEqual(
                pulse_stripe_winner(source, k, horizon) is not None,
                universal_circle_cover(differences[-1]),
            )

    def test_circle_gap_sharpness(self):
        for s in (F(85), F(275), F(85) - F(1, 1000),
                  F(275) + F(1, 1000)):
            computed = universal_circle_cover(s)
            self.assertEqual(computed, 85 <= s <= 275)
            points = sorted({F(0), s % 360, (-s) % 360})
            gaps = [points[(j + 1) % len(points)] - points[j]
                    if j + 1 < len(points) else 360 - points[j] + points[0]
                    for j in range(len(points))]
            self.assertEqual(computed, max(gaps) <= 190)
            self.assertEqual(dead_phase_width(s), max(F(0), max(gaps) - 190))

    def test_every_bad_class_has_exact_local_counterexample(self):
        for k in (1, GOOD_LO - 1, GOOD_HI + 1, D - 2, D - 1, D,
                  D + GOOD_LO - 1, 10**6 * D):
            source = bad_class_source(k)
            self.assertTrue(safe(source))
            self.assertIsNone(pulse_stripe_winner(source, k, 2))
        with self.assertRaises(ValueError):
            bad_class_source(GOOD_LO)

    def test_bad_class_dead_and_three_way_windows_are_antipodal(self):
        for k in (1, 88, GOOD_LO - 1, GOOD_HI + 1, 150000,
                  1000000 * D):
            delta = pulse_differences(k, 2)[-1]
            windows = bad_class_phase_windows(delta)
            self.assertEqual(windows["triple_width"]
                             - windows["dead_width"], 20)
            self.assertGreater(windows["triple_width"], 20)
            self.assertEqual((windows["dead_center"]
                              - windows["triple_center"]) % 360, 180)
            for a in (-1, 0, 1):
                self.assertTrue(-110 <= wrap(windows["triple_center"]
                                              + a * delta) <= 80)
                self.assertFalse(-110 <= wrap(windows["dead_center"]
                                               + a * delta) <= 80)
        with self.assertRaises(ValueError):
            bad_class_phase_windows(pulse_differences(GOOD_LO, 2)[-1])

    def test_antipodal_pair_cannot_both_enter_bad_dead_arc(self):
        for k in (1, 88, GOOD_LO - 1, GOOD_LO,
                  GOOD_HI + 1, 150000):
            delta = pulse_differences(k, 2)[-1]
            for first in (F(0), F(37), F(100), F(165), F(280)):
                for shift in (F(170), F(175), F(180), F(185), F(190)):
                    second = (first + shift) % 360
                    self.assertTrue(separated_phase_pair_guarantees_survival(
                        delta, first, second))
                    self.assertTrue(any(-110 <= wrap(phase + a * delta) <= 80
                                        for phase in (first, second)
                                        for a in (-1, 0, 1)))

    def test_wrap_is_exact_fraction(self):
        self.assertEqual(wrap(F(180)), F(-180))
        self.assertEqual(wrap(F(-180)), F(-180))
        self.assertEqual(wrap(F(180) - F(1, 7)), F(180) - F(1, 7))


if __name__ == "__main__":
    unittest.main()
