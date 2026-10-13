"""An exact compressed one-step predecessor schema for EVERY future cycle.

Cycle entry N_k=180000*k-43000; phase j=0,...,179999 uses
q=360*k-85+(j+1)/500. All possible wrap indices are represented by one
integer parameter, with affine bounds after splitting k modulo 30.
The number of wrap branches can grow without enumerating them in the schema.

This proves an operator representation, not the existence of a family it
maps into itself and not infinite survival of the original start.
"""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path

import sympy as sp


PERIOD = 180000
LEFT, RIGHT = F(-110), F(80)


def phase_q(k, phase):
    if type(k) is not int or k < 1 or type(phase) is not int or not 0 <= phase < PERIOD:
        raise ValueError('k>=1 and phase in 0..179999 required')
    return F(360*k-85) + F(phase+1, 500)


def ceil_fraction(value):
    return -((-value.numerator) // value.denominator)


def wrap_schema(phase, action, residue):
    if (type(phase) is not int or not 0 <= phase < PERIOD or
            type(action) is not int or action not in (-1, 0, 1) or
            type(residue) is not int or not 0 <= residue < 30):
        raise ValueError('invalid phase, action or k residue')
    offset = -85 + F(phase+1, 500)
    lo_slope, hi_slope = action-F(11, 30), action+F(4, 15)
    return dict(k_residue=residue, k_modulus=30,
        quotient_minimum=1 if residue == 0 else 0,
        lower_slope=30*action-11,
        lower_intercept=ceil_fraction(lo_slope*residue-F(19, 18)+lo_slope*offset/360),
        upper_slope=30*action+8,
        upper_intercept=int((hi_slope*residue+F(19, 18)+hi_slope*offset/360)//1))


def wrap_bounds(k, phase, action):
    phase_q(k, phase)
    quotient, residue = divmod(k, 30)
    schema = wrap_schema(phase, action, residue)
    return (schema['lower_slope']*quotient + schema['lower_intercept'],
            schema['upper_slope']*quotient + schema['upper_intercept'])


def pullback_rows(rows, phase, action):
    """Symbolic half-planes in (previous,current), parameterized by k,m.

    Target row u*current+v*following<=w becomes
    -v*previous+(u+v*c)*current<=w-v*a*q+360*v*m.
    Target rows may also be points/segments expressed by paired inequalities.
    Safety rows for the SOURCE must be included separately by the caller.
    """
    if type(phase) is not int or not 0 <= phase < PERIOD:
        raise ValueError('invalid phase')
    if type(action) is not int or action not in (-1, 0, 1):
        raise ValueError('invalid action')
    k, turns = sp.symbols('k m', integer=True)
    q = 360*k-85+sp.Rational(phase+1, 500)
    coefficient = 2+q/300
    result = []
    for row in rows:
        if len(row) != 3 or any(sp.sympify(value).has(sp.Float) for value in row):
            raise ValueError('three exact half-plane coefficients required')
        u, v, w = map(sp.sympify, row)
        result.append(tuple(sp.expand(value) for value in
            (-v, u+v*coefficient, w-v*action*q+360*v*turns)))
    return tuple(result)


def verify_symbolic_schema():
    k, phase, quotient, residue, turns, x, y, u, v, w = sp.symbols(
        'k j ell r m x y u v w')
    offset = -85+(phase+1)/500
    q, coefficient = 360*k+offset, 2+(360*k+offset)/300
    checks = []
    for action in (-1, 0, 1):
        direct_lo = (coefficient*(-110)-160+action*q)/360
        direct_hi = (coefficient*80+220+action*q)/360
        lo = (30*action-11)*quotient + (action-sp.Rational(11,30))*residue \
             - sp.Rational(19,18)+(action-sp.Rational(11,30))*offset/360
        hi = (30*action+8)*quotient + (action+sp.Rational(4,15))*residue \
             + sp.Rational(19,18)+(action+sp.Rational(4,15))*offset/360
        checks.extend((sp.expand(direct_lo.subs(k, 30*quotient+residue)-lo) == 0,
                       sp.expand(direct_hi.subs(k, 30*quotient+residue)-hi) == 0))
        following = coefficient*y-x+action*q-360*turns
        inverse_row = -v*x+(u+v*coefficient)*y-(w-v*action*q+360*v*turns)
        checks.append(sp.expand(u*y+v*following-w-inverse_row) == 0)
    if not all(checks):
        raise ArithmeticError('universal predecessor identity failed')
    return dict(kind='exact_all_k_predecessor_schema_v1', ok=True,
        algebraic_identities_verified=len(checks), cycle_period_frames=PERIOD,
        entry_frame='180000*k-43000',
        q='360*k-85+(j+1)/500', phase_range='0<=j<180000', k_range='k>=1',
        wrap_parameterization='k=30*ell+r, 0<=r<30; m_min(ell)<=m<=m_max(ell)',
        quotient_minimum='ell>=1 if r=0, otherwise ell>=0',
        lower_slope='30*a-11', upper_slope='30*a+8',
        all_k_exact_one_step_predecessor_representation_proven=True,
        actual_inductive_family_found=False,
        true_start_infinite_survival_proven=False,
        scope=('exact one-step operator for every k, phase and safe target; '
               'requires source safety clipping and an all-phase covering family'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = verify_symbolic_schema()
    report['q1080_center_zero_action_wrap_bounds'] = list(wrap_bounds(3, 42499, 0))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
