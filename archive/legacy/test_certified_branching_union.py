from fractions import Fraction as F
import unittest

from certified_markov import ConvexPolygon as Polygon, contains_point, verify_markov_edge
from certified_branching_union import verify_branching_edge, verify_union_coverage


class BranchingUnionTests(unittest.TestCase):
    def test_successor_split_accepts_what_single_cell_rule_rejects(self):
        source = Polygon.rectangle(-1, 1, -1, 1)
        targets = (Polygon.rectangle(-1, 0, -4, 4),
                   Polygon.rectangle(0, 1, -4, 4))
        self.assertEqual(verify_markov_edge(source, F(1), 0, targets)['reason'],
                         'uncovered_image')
        self.assertTrue(verify_branching_edge(source, F(1), 0, targets)['ok'])

    def test_gap_returns_an_actual_exact_uncovered_point(self):
        source = Polygon.rectangle(-1, 1, -1, 1)
        targets = (Polygon.rectangle(-1, F(-1, 10), -4, 4),
                   Polygon.rectangle(F(1, 10), 1, -4, 4))
        result = verify_branching_edge(source, F(1), 0, targets)
        self.assertFalse(result['ok'])
        point = tuple(F(value) for value in result['uncovered_point'])
        self.assertFalse(any(contains_point(target, point) for target in targets))
        # Independent inverse calculation verifies that it comes from source.
        previous = F(601, 300)*point[0] - point[1]
        self.assertTrue(contains_point(source, (previous, point[0])))

    def test_diagonal_closed_seam_and_overlap_are_covered(self):
        source = Polygon.rectangle(-1, 1, -1, 1)
        triangles = (Polygon(((F(-1),F(-1)),(F(1),F(-1)),(F(1),F(1)))),
                     Polygon(((F(-1),F(-1)),(F(1),F(1)),(F(-1),F(1)))))
        self.assertTrue(verify_union_coverage(source, triangles)['ok'])
        self.assertTrue(verify_union_coverage(source, (
            Polygon.rectangle(-1, F(1, 4), -1, 1),
            Polygon.rectangle(F(-1, 4), 1, -1, 1)))['ok'])

    def test_internal_hole_is_not_hidden_by_a_convex_hull(self):
        source = Polygon.rectangle(-2, 2, -2, 2)
        ring = (Polygon.rectangle(-2, -1, -2, 2),
                Polygon.rectangle(1, 2, -2, 2),
                Polygon.rectangle(-1, 1, -2, -1),
                Polygon.rectangle(-1, 1, 1, 2))
        result = verify_union_coverage(source, ring)
        self.assertFalse(result['ok'])
        point = tuple(F(value) for value in result['uncovered_point'])
        self.assertTrue(-1 < point[0] < 1 and -1 < point[1] < 1)

    def test_boundary_vertex_missing_has_positive_area_witness(self):
        source = Polygon.rectangle(-1, 1, -1, 1)
        triangle = Polygon(((F(-1),F(-1)),(F(1),F(-1)),(F(-1),F(1))))
        result = verify_union_coverage(source, (triangle,))
        self.assertFalse(result['ok'])
        self.assertFalse(contains_point(triangle, tuple(F(v) for v in result['uncovered_point'])))

    def test_unsafe_image_and_inexact_parameters_rejected(self):
        source = Polygon.rectangle(79, 80, 79, 80)
        safe = Polygon.rectangle(-110, 80, -110, 80)
        self.assertEqual(verify_branching_edge(source, F(360), 0, (safe,))['reason'],
                         'unsafe_image')
        with self.assertRaises(ValueError):
            verify_branching_edge(safe, 1.0, 0, (safe,))


if __name__ == '__main__':
    unittest.main()
