import unittest
from fractions import Fraction as F
from analyze_infinite_survival import (stable_slope_bounds,
    stable_slope_bessel_parameters, stable_coordinate_transition,
    angle_pair_transition, equilibrium_lattice_certificate, wrap)


class InfiniteSurvivalTests(unittest.TestCase):
    def test_graph_invariance_identity(self):
        # Algebraic identity for any positive next slope, any integer turn count.
        for q in (F(501,500),F(360),F(100000)):
            for next_h in (F(1,20),F(2),F(1000)):
                h=q/300+next_h/(1+next_h)
                for b in (F(-110),F(-1),F(0),F(80)):
                    for m in (-100,0,20):
                        v=360*m-h*b
                        nv=v+b*q/300
                        nb=wrap(b+nv)
                        self.assertEqual(nb,b/(1+next_h))
                        self.assertEqual(nv,360*m-next_h*nb)
                        self.assertTrue(-110<=nb<=80)

    def test_bounds_nested_and_recurrence(self):
        short=stable_slope_bounds(8,16)
        long=stable_slope_bounds(8,32)
        for t in range(9):
            self.assertLessEqual(short[t][0],long[t][0])
            self.assertLessEqual(long[t][1],short[t][1])
        lo,hi=long[1];c=F(501,150000)
        self.assertEqual(long[0],(c+lo/(1+lo),c+hi/(1+hi)))

    def test_bessel_continued_fraction_indexing(self):
        # For d_t=1+h_t, d_t=(2+c_t)-1/d_(t+1).  DLMF 10.10.1
        # uses 2*nu/z as the matching continued-fraction coefficient.
        for t in (0,1,179500,1_122_507):
            p=stable_slope_bessel_parameters(t)
            self.assertEqual(p['continued_fraction_coefficient'],
                             p['recurrence_coefficient'])
            self.assertEqual(p['recurrence_coefficient'],
                             2+F(501+t,150000))

    def test_deviation_from_infinite_graph_is_forward_expanding(self):
        # Let e=v+h_t*b-360*m.  While the same wrap integer m applies,
        # e_(t+1)=(1+h_(t+1))*(e+a*q).  Thus the zero-input graph is exact
        # but not a robust attracting tube.
        for q in (F(501,500),F(720),F(100000)):
            for next_h in (F(1,20),F(3),F(1000)):
                h=q/300+next_h/(1+next_h);gain=1+next_h
                for b,e,a,m in ((F(1),F(1,1000),0,0),
                                (F(-2),F(1,7),-1,3),
                                (F(3),F(-2,9),1,-2)):
                    v=360*m-h*b+e
                    nv=v+a*q+b*q/300
                    nb=b+nv-360*m
                    next_e=nv+next_h*nb-360*m
                    self.assertEqual(nb,b/gain+e+a*q)
                    self.assertEqual(next_e,gain*(e+a*q))

    def test_stable_coordinate_is_exactly_conjugate_to_physics(self):
        for q in (F(501,500),F(360),F(2966022,1000)):
            for next_h in (F(1,20),F(7),F(1000)):
                d=1+next_h
                h=q/300+next_h/d
                for b,v,a in ((F(0),F(1),-1),(F(79),F(-13),0),
                              (F(-109),F(721),1)):
                    p=v+h*b
                    nv=v+a*q+b*q/300
                    nb=wrap(b+nv)
                    bp,pp=stable_coordinate_transition(b,p,q,next_h,a)
                    self.assertEqual(bp,nb)
                    self.assertEqual(pp,nv+next_h*nb)

    def test_stable_coordinate_closes_modulo_360(self):
        b,p,q,next_h,a=F(17),F(23,7),F(501,500),F(11,3),1
        first=stable_coordinate_transition(b,p,q,next_h,a)
        shifted=stable_coordinate_transition(b,p+720,q,next_h,a)
        self.assertEqual(first[0],shifted[0])
        self.assertEqual(first[1]+720,shifted[1])

    def test_angle_pair_map_is_exactly_conjugate_to_physics(self):
        cases=((F(0),F(1)),(F(79),F(-13)),(F(-109),F(721)))
        for q in (F(501,500),F(360),F(2966022,1000)):
            for b,v in cases:
                previous=wrap(b-v)
                for a in (-1,0,1):
                    nv=v+a*q+b*q/300
                    nb=wrap(b+nv)
                    self.assertEqual(angle_pair_transition(previous,b,q,a),nb)

    def test_true_start_is_minus_one_zero_angle_pair(self):
        previous,current=F(-1),F(0)
        q=F(501,500)
        for action in (-1,0,1):
            expected=wrap(F(1)+action*q)
            self.assertEqual(angle_pair_transition(previous,current,q,action),expected)

    def test_lattice_does_not_exclude_invariant_initial_state(self):
        for state in ((0,0),(0,360),(0,-720)):
            r=equilibrium_lattice_certificate(6,state)
            self.assertEqual(r['frames_not_excluded'],list(range(1,7)))

    def test_true_initial_state_excluded(self):
        result=equilibrium_lattice_certificate(20)
        self.assertTrue(result['all_checked_frames_proven_unreachable'])
        self.assertTrue(result['three_adic_velocity_obstruction']
                              ['all_checked_frames_have_exact_gap_one'])


if __name__=='__main__':unittest.main()
