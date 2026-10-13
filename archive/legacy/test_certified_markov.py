import unittest
from fractions import Fraction as F

from certified_markov import (ConvexPolygon,clip_halfplane,contained,
                              affine_wrapped_pieces,verify_markov_edge,
                              verify_markov_certificate,verify_finite_markov_tube,
                              contains_point,
                              preimage_on_branch)


class CertifiedMarkovTests(unittest.TestCase):
    def test_rejects_nonconvex_certificate_polygon(self):
        with self.assertRaises(ValueError):
            ConvexPolygon(((F(0),F(0)),(F(2),F(0)),(F(1),F(1)),
                           (F(2),F(2)),(F(0),F(2))))

    def test_exact_halfplane_clip(self):
        square=ConvexPolygon.rectangle(-2,2,-2,2)
        clipped=clip_halfplane(square,F(1),F(0),F(0))
        self.assertEqual(set(clipped.vertices),
                         {(F(-2),F(-2)),(F(0),F(-2)),
                          (F(0),F(2)),(F(-2),F(2))})

    def test_tangent_clip_has_no_positive_area(self):
        square=ConvexPolygon.rectangle(-2,2,-2,2)
        self.assertIsNone(clip_halfplane(square,F(1),F(0),F(-2)))

    def test_convex_containment(self):
        outer=ConvexPolygon.rectangle(-10,10,-10,10)
        self.assertTrue(contained(ConvexPolygon.rectangle(-1,1,-2,2),outer))
        self.assertFalse(contained(ConvexPolygon.rectangle(-1,11,-2,2),outer))
        self.assertTrue(contains_point(outer,(F(0),F(0))))
        self.assertFalse(contains_point(outer,(F(11),F(0))))

    def test_affine_map_splits_wrap_seam(self):
        # At q=360 the raw second coordinate is (16/5)*y-x.  This box
        # straddles raw=180, so the exact image must use two wrap branches.
        source=ConvexPolygon.rectangle(-1,1,55,57)
        pieces=affine_wrapped_pieces(source,F(360),0)
        self.assertGreaterEqual(len(pieces),2)
        for _,_,image in pieces:
            self.assertTrue(all(F(-180)<=y<=F(180) for _,y in image.vertices))

    def test_small_markov_cell_has_certified_edge(self):
        source=ConvexPolygon.rectangle(-1,1,-1,1)
        safe_square=ConvexPolygon.rectangle(-110,80,-110,80)
        result=verify_markov_edge(source,F(90),0,(safe_square,))
        self.assertTrue(result['ok'],result)

    def test_exact_branch_preimage_round_trip(self):
        target=ConvexPolygon.rectangle(-20,30,-10,40)
        source=preimage_on_branch(target,F(360),-1,0,clip_safe=False)
        pieces=affine_wrapped_pieces(source,F(360),-1)
        self.assertEqual(len(pieces),1)
        self.assertTrue(contained(pieces[0][2],target))
        self.assertTrue(contained(target,pieces[0][2]))

    def test_unsafe_full_square_is_rejected_at_control_collapse(self):
        safe_square=ConvexPolygon.rectangle(-110,80,-110,80)
        result=verify_markov_edge(safe_square,F(360),0,(safe_square,))
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'],'unsafe_image')

    def test_portable_exact_certificate(self):
        certificate={
            'cells':[
                {'vertices':[['-1','-1'],['1','-1'],['1','1'],['-1','1']]},
                {'vertices':[['-110','-110'],['80','-110'],['80','80'],['-110','80']]},
            ],
            'edges':[{'source':0,'q':'90','action':0,'targets':[1]}],
        }
        result=verify_markov_certificate(certificate)
        self.assertTrue(result['ok'],result)

    def test_certificate_rejects_inexact_float(self):
        certificate={
            'cells':[{'vertices':[['-1','-1'],['1','-1'],['1','1'],['-1','1']]}],
            'edges':[{'source':0,'q':90.0,'action':0,'targets':[0]}],
        }
        with self.assertRaises(ValueError):
            verify_markov_certificate(certificate)

    def test_layered_certificate_requires_start_and_all_edges(self):
        from build_branching_markov_tube import build
        certificate,_=build(3,16)
        self.assertTrue(verify_finite_markov_tube(certificate)['ok'])
        removed=certificate['edges'].pop(0)
        self.assertEqual(verify_finite_markov_tube(certificate)['reason'],
                         'missing_layer_edge')
        certificate['edges'].insert(0,removed)
        certificate['initial_pair']=['81','81']
        self.assertEqual(verify_finite_markov_tube(certificate)['reason'],
                         'initial_not_covered')

    def test_layered_certificate_rejects_wrong_time_or_target(self):
        from build_branching_markov_tube import build
        certificate,_=build(2,8)
        self.assertTrue(verify_finite_markov_tube(certificate)['ok'])
        first=certificate['edges'][0]
        original=first['q'];first['q']='360'
        self.assertEqual(verify_finite_markov_tube(certificate)['reason'],
                         'wrong_q_for_layer')
        first['q']=original;first['targets']=[first['source']]
        self.assertEqual(verify_finite_markov_tube(certificate)['reason'],
                         'target_in_wrong_layer')


if __name__=='__main__':unittest.main()
