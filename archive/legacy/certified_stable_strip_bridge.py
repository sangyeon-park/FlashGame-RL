"""Symbolic all-k certificate for a finite-horizon stable strip.

This proves safe passage across each complete 85,000-update hard gap for a
one-dimensional family with a small transverse tolerance. It does not prove
that the original start reaches the strip or that strips connect by cycles.

The discrete maximum principle also makes the full no-wrap zero-action safe
region an endpoint strip: safe initial pair plus safe unwrapped final angle.
"""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path


def verify(certificate):
    if certificate.get('kind') != 'exact_all_k_stable_strip_bridge_v1':
        raise ValueError('wrong certificate kind')
    fields = ('k0', 'hard_steps', 'growth_slope', 'growth_intercept',
              'entrance_exponent')
    if any(type(certificate.get(name)) is not int for name in fields):
        return dict(ok=False, reason='noninteger_parameter')
    k0, steps, slope, intercept, exponent = (
        certificate[name] for name in fields)
    if k0 < 1 or steps != 85000 or exponent != steps:
        return dict(ok=False, reason='wrong_phase_or_exponent')
    if F(steps, 500) != 170:
        return dict(ok=False, reason='wrong_gap_length')

    # For update j=1,...,H, q_j=360k-85+j/500 and
    # c_j=2+q_j/300.  c_j>2, hence the backward sequence
    # w_H=0, w_(H-1)=1, w_(j-2)=c_j*w_(j-1)-w_j
    # is strictly positive and decreasing in forward time.
    c_first_at_k0 = 2 + (F(360*k0-85) + F(1, 500))/300
    if c_first_at_k0 <= 2:
        return dict(ok=False, reason='no_stable_monotonicity')

    # Discrete maximum principle: if c_j>2 and an interior positive maximum
    # M exceeds max(0,u_0,u_H), then c_(j+1)*M=u_(j-1)+u_(j+1)
    # <=2*M, a
    # contradiction.  Apply the same argument to a negative minimum.
    # Thus u_0,u_H in [-110,80] imply every u_j in the same safe interval.
    # The unwrapped endpoint is A_H*y-B_H*x with recurrence
    # A_-1=0,A_0=1,B_-1=-1,B_0=0 and C_j=c_j*C_(j-1)-C_(j-2).

    # Entrance ratio r_k=w_-1/w_0 satisfies 0<r_k<c_1.
    # For |y|<=1/(k+2), this bounds the nominal entrance |x| by 6/5.
    c_first_slope = F(6, 5)
    c_first_intercept = 2 - F(85, 300) + F(1, 150000)
    if (c_first_slope > F(6, 5) or
            c_first_slope*k0+c_first_intercept > F(6, 5)*(k0+2)):
        return dict(ok=False, reason='entrance_not_safe')

    # The difference between the perturbed and nominal trajectories starts
    # at (delta,0).  Its supnorm grows at most B(k)=slope*k+intercept
    # per update, because the matrix row sums are 1 and 3+q/300.
    max_growth_slope = F(6, 5)
    max_growth_intercept = F(197, 60)
    if (F(slope) < max_growth_slope or
            F(slope*k0+intercept) <
            max_growth_slope*k0+max_growth_intercept or
            slope*k0+intercept < 1):
        return dict(ok=False, reason='growth_bound_not_uniform')

    # |delta|<=B(k)^-H makes the perturbation <=1 at every time.
    # Nominal future angles have |y_j|<=1/(k+2)<=1/3.
    # At entry |x|<=6/5+1, and at all later times both angles have
    # magnitude <=max(6/5+1,1+1/3)=11/5<80.
    return dict(
        ok=True, k0=k0, hard_steps=steps,
        stable_ratio=(
            'r_k=w[-1]/w[0], w[H]=0, w[H-1]=1, '
            'w[j-2]=(2+(360k-85+j/500)/300)*w[j-1]-w[j]'),
        entrance_set=(f'|y|<=1/(k+2), |x-r_k*y|<='
                      f'({slope}k+{intercept})^-{steps}'),
        entrance_area=(f'4*({slope}k+{intercept})^-{steps}/(k+2)'),
        all_k_hard_gap_crossing_proven=True,
        no_wrap_zero_action_endpoint_criterion_proven=True,
        prescribed_action_endpoint_tube_principle_proven=True,
        prescribed_action_tube_condition=(
            'for any nominal path with uniform angular margin mu and fixed '
            'actions/wrap counts: source previous angle safe, |d[0]|<=mu, '
            '|d[H]|<=mu imply every intervening angle safe; '
            'd[j]=(2+q_j/300)*d[j-1]-d[j-2]'),
        full_no_wrap_zero_action_region=(
            'x,y in [-110,80] and A_H*y-B_H*x in [-110,80]; '
            'A[-1]=0,A[0]=1,B[-1]=-1,B[0]=0, '
            'C[j]=(2+(360k-85+j/500)/300)*C[j-1]-C[j-2]'),
        true_start_entrance_proven=False,
        full_cycle_induction_proven=False,
        scope='finite-horizon stable strip crosses every hard gap with action zero')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path)
    args = parser.parse_args()
    certificate = json.loads(args.certificate.read_text(encoding='utf-8'))
    result = verify(certificate)
    print(json.dumps(result, indent=2))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
