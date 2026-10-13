from fractions import Fraction as F
import unittest
from audit_controlled_safety import max_gap,coverage


class CoverageTests(unittest.TestCase):
    def test_exact_gap_equivalence(self):
        for numerator in range(3600):
            q=F(numerator,10)
            self.assertEqual(coverage(q),F(86)<=q<=F(274))

    def test_not_forward_invariant(self):
        self.assertTrue(coverage(F(274)))
        self.assertFalse(coverage(F(274)+F(1,500)))

    def test_control_collapse(self):
        self.assertEqual(max_gap(F(360)),360)
        self.assertFalse(coverage(F(360)))

    def test_margin(self):
        self.assertTrue(coverage(F(85),F(0)))
        self.assertFalse(coverage(F(85),F(1)))


if __name__=='__main__':unittest.main()
