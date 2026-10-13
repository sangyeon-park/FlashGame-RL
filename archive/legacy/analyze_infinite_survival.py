"""Exact-rational finite reachability certificates, NOT a Ruffle infinity proof.

Model: q_t=1+t/500, v'=v+a*q'+b*q'/300, b'=wrap(b+v').
The certificates distinguish a proven invariant subset from the full viability kernel.
"""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form

D=150000
BESSEL_ARGUMENT=300000
BESSEL_ORDER_OFFSET=300501


def stable_slope_bessel_parameters(frame):
    """Return the exact continued-fraction parameters for d_t=1+h_t.

    d_t = J_(nu-1)(z)/J_nu(z), where z=300000 and
    nu=frame+300501.  This function records the algebraic indexing only;
    no floating-point Bessel evaluation is used by the certificates.
    """
    if frame<0:raise ValueError('frame must be nonnegative')
    nu=frame+BESSEL_ORDER_OFFSET
    return dict(frame=frame,argument=BESSEL_ARGUMENT,order=nu,
        continued_fraction_coefficient=F(2*nu,BESSEL_ARGUMENT),
        recurrence_coefficient=F(frame+300501,150000),
        expression=f'J_{nu-1}({BESSEL_ARGUMENT})/J_{nu}({BESSEL_ARGUMENT})')


def stable_slope_bounds(last_frame, tail=512):
    """Enclose h_t=c_t+h_(t+1)/(1+h_(t+1)), c_t=q_(t+1)/300.

The infinite fixed sequence exists uniquely in h_t in [c_t,c_t+1].
Backwards maps are monotone contractions. All endpoints are exact Fractions.
"""
    end=last_frame+tail
    c=F(501+end,D)
    lo,hi=c,c+1
    bounds={}
    for t in range(end-1,-1,-1):
        c=F(501+t,D)
        lo,hi=c+lo/(1+lo),c+hi/(1+hi)
        if t<=last_frame:bounds[t]=(lo,hi)
    return bounds


def wrap(x):
    return x-360*((x+180)//360)


def stable_coordinate_transition(b,p,q,next_h,action):
    """Exact controlled transition in p_t=v_t+h_t*b_t coordinates.

    Here h_t=q/300+h_(t+1)/(1+h_(t+1)).  The returned p is not wrapped;
    adding a multiple of 360 to p only adds the same multiple to next_p,
    so (b, p mod 360) is a closed controlled state.
    """
    d=1+next_h
    raw=b/d+p+action*q
    turns=(raw+180)//360
    next_b=raw-360*turns
    x=p+action*q-360*turns
    next_p=360*turns+d*x
    return next_b,next_p


def angle_pair_transition(previous_angle,current_angle,q,action):
    """Velocity-free exact physics on two consecutive normalized angles."""
    return wrap((2+q/300)*current_angle-previous_angle+action*q)


def prime_valuation(value,prime):
    value=abs(int(value))
    if value==0:return None
    result=0
    while value%prime==0:
        value//=prime;result+=1
    return result


def exact_short_reach(depth):
    bounds=stable_slope_bounds(depth)
    states={(F(0),F(1))}
    counts=[]
    for t in range(depth+1):
        possible=0
        lo,hi=bounds[t]
        for b,v in states:
            if b==0:
                possible+=int(v%360==0)
            else:
                # Graph family v=360*m-h_t*b, all integer m.
                low,high=sorted(((v+lo*b)/360,(v+hi*b)/360))
                ceil_low=-((-low.numerator)//low.denominator)
                floor_high=high.numerator//high.denominator
                possible+=int(ceil_low<=floor_high)
        counts.append(dict(frame=t,safe_distinct_states=len(states),
                           states_not_excluded_from_stable_graph=possible))
        if t==depth:break
        q=F(501+t,500)
        nxt=set()
        for b,v in states:
            for a in (-1,0,1):
                nv=v+a*q+b*q/300;nb=wrap(b+nv)
                if -110<=nb<=80:nxt.add((nb,nv))
        states=nxt
    return counts,bounds[0]


def equilibrium_lattice_certificate(horizon, initial=(0,1)):
    """Necessary lattice test for b=0,v=360*m; allows ANY integer actions/wraps.

Scale x_t=(b_t,v_t) by D**t. Propagate affine integer lattice containing
every trajectory, dropping safety and ternary-action restrictions.
Exclusion from this superset is an exact finite-time impossibility certificate.
"""
    offset=Matrix(initial);generators=Matrix.zeros(2,0);power=1
    not_excluded=[];three_adic_gap_counts={}
    for t in range(1,horizon+1):
        Q=500+t;A=Matrix([[D+Q,D],[Q,D]])
        offset=A*offset
        generators=hermite_normal_form((A*generators).row_join(
            Matrix([300*Q*power,300*Q*power])).row_join(Matrix([-360*power*D,0])))
        power*=D
        lattice=hermite_normal_form(generators.row_join(Matrix([0,360*power])))
        h00,h01,h11=int(lattice[0,0]),int(lattice[0,1]),int(lattice[1,1])
        x,y=int(offset[0]),int(offset[1])
        offset_v3=prime_valuation(y,3)
        gap=None if offset_v3 is None else prime_valuation(h11,3)-offset_v3
        gap_key='zero_offset' if gap is None else str(gap)
        three_adic_gap_counts[gap_key]=three_adic_gap_counts.get(gap_key,0)+1
        member=(y%h11==0 and (x-h01*(y//h11))%h00==0)
        if member:not_excluded.append(t)
        if t%100==0:print('Exact lattice horizon',t,'not excluded',len(not_excluded),flush=True)
    return dict(checked_frames=horizon,frames_not_excluded=not_excluded,
                all_checked_frames_proven_unreachable=not not_excluded,
                three_adic_velocity_obstruction=dict(
                    valuation_gap_counts=three_adic_gap_counts,
                    all_checked_frames_have_exact_gap_one=(three_adic_gap_counts=={'1':horizon}),
                    meaning=('The relaxed target/control lattice velocity modulus has one '
                             'more factor of 3 than the uncontrolled initial-state offset.')),
                target='b=0,v=360*m for ANY integer m',
                scope='exact rational model, finite horizon only; no claim about other invariant sets')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--exact-depth',type=int,default=8)
    p.add_argument('--lattice-horizon',type=int,default=1000)
    a=p.parse_args()
    if not 0<=a.exact_depth<=11 or a.lattice_horizon<1:p.error('Use depth 0..11 and positive horizon')
    counts,(lo,hi)=exact_short_reach(a.exact_depth)
    lattice=equilibrium_lattice_certificate(a.lattice_horizon)
    result=dict(model='exact rational q=1+t/500, normalized angle; NOT IEEE/Ruffle arithmetic',
                stable_graph='v=360*m-h_t*b, -110<=b<=80; action 0 forever',
                stable_slope_closed_form=dict(
                    d_t='1+h_t=J_(t+300500)(300000)/J_(t+300501)(300000)',
                    source='NIST DLMF 10.10.1 continued fraction',
                    irrationality=(
                        'Every h_t is irrational: the relevant Bessel values are nonzero '
                        'because their orders exceed the argument, and Zhou Theorem 2 '
                        'makes 300000*J_(s+1)(300000)/J_s(300000) irrational.')),
                h0_lower=str(lo),h0_upper=str(hi),h0_approx=float((lo+hi)/2),
                exact_short_search=counts,equilibrium_certificate=lattice,
                overall_verdict='Invariant subset constructed; reachability from true start remains unresolved beyond bounded exclusions')
    folder=Path('measurements/infinite_survival');folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'exact{a.exact_depth}_lattice{a.lattice_horizon}.json'
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'short_search':counts,'equilibrium_certificate':lattice,'h0_approx':result['h0_approx']},indent=2))
    print('Report:',path)


if __name__=='__main__':main()
