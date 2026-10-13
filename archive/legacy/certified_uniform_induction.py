"""Conservative all-time symbolic box-family checker for exact stork physics.

Every bound is a rational function of the update index t, represented by
low-to-high exact polynomial coefficient lists.  A polynomial inequality is
accepted only when its coefficients after shifting t=t0+s are nonnegative.
This is sufficient for every integer t>=t0, but intentionally incomplete.

Cells may choose different actions, so a finite cell family represents a
state-dependent switching rule.  This checker does not yet encode policies
whose cell structure depends on t modulo the 180000-update q cycle.
"""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import sympy as sp

T=sp.Symbol('t', integer=True, nonnegative=True)
S=sp.Symbol('s', integer=True, nonnegative=True)


def exact(value):
    if isinstance(value,(bool,float)):
        raise ValueError('all certificate coefficients must be exact')
    return F(value)


def polynomial(coefficients):
    if not isinstance(coefficients,list) or not coefficients:
        raise ValueError('nonempty coefficient list required')
    return sum(sp.Rational(exact(value).numerator,exact(value).denominator)*T**i
               for i,value in enumerate(coefficients))


def nonnegative_polynomial(expr,t0,strict=False):
    shifted=sp.Poly(sp.expand(expr.subs(T,S+t0)),S,domain='QQ')
    coefficients=shifted.all_coeffs()
    return all(value>=0 for value in coefficients) and (
        not strict or shifted.eval(0)>0)


def rational_bound(record,t0):
    if not isinstance(record,dict) or set(record)!={'num','den'}:
        raise ValueError('bound must have num and den coefficient lists')
    numerator=polynomial(record['num'])
    denominator=polynomial(record['den'])
    if not nonnegative_polynomial(denominator,t0,strict=True):
        raise ValueError('denominator positivity not certified')
    return numerator/denominator


def universally_leq(left,right,t0):
    numerator,denominator=sp.fraction(sp.together(right-left))
    return (nonnegative_polynomial(denominator,t0,strict=True) and
            nonnegative_polynomial(numerator,t0))


def verify_uniform_induction(certificate):
    if certificate.get('kind')!='exact_uniform_box_induction_v1':
        raise ValueError('unsupported certificate kind')
    t0=certificate['t0']
    if type(t0) is not int or t0<0:
        raise ValueError('nonnegative integer t0 required')
    cells=[]
    for record in certificate['cells']:
        if set(record)!={'previous_lo','previous_hi','current_lo','current_hi'}:
            raise ValueError('invalid cell bounds')
        cell={name:rational_bound(value,t0) for name,value in record.items()}
        checks=((cell['previous_lo'],cell['previous_hi']),
                (cell['current_lo'],cell['current_hi']),
                (sp.Integer(-110),cell['previous_lo']),
                (cell['previous_hi'],sp.Integer(80)),
                (sp.Integer(-110),cell['current_lo']),
                (cell['current_hi'],sp.Integer(80)))
        if not all(universally_leq(lo,hi,t0) for lo,hi in checks):
            return dict(ok=False,reason='unsafe_or_empty_cell')
        cells.append(cell)
    if not cells:return dict(ok=False,reason='empty_family')
    edges=certificate['edges'];covered=set()
    q=(501+T)/500
    coefficient=2+q/300
    for index,edge in enumerate(edges):
        source_index=edge['source'];target_index=edge['target']
        action=edge['action']
        if (type(source_index) is not int or not 0<=source_index<len(cells) or
                type(target_index) is not int or not 0<=target_index<len(cells) or
                type(action) is not int or action not in (-1,0,1)):
            return dict(ok=False,reason='invalid_edge',edge=index)
        turns=polynomial(edge['turns'])
        if any(exact(value).denominator!=1 for value in edge['turns']):
            return dict(ok=False,reason='noninteger_wrap_count',edge=index)
        source=cells[source_index]
        target={name:value.subs(T,T+1) for name,value in cells[target_index].items()}
        raw_lo=(coefficient*source['current_lo']-
                source['previous_hi']+action*q-360*turns)
        raw_hi=(coefficient*source['current_hi']-
                source['previous_lo']+action*q-360*turns)
        checks=((target['previous_lo'],source['current_lo']),
                (source['current_hi'],target['previous_hi']),
                (target['current_lo'],raw_lo),
                (raw_hi,target['current_hi']))
        if not all(universally_leq(lo,hi,t0) for lo,hi in checks):
            return dict(ok=False,reason='edge_not_inductive',edge=index)
        covered.add(source_index)
    if covered!=set(range(len(cells))):
        return dict(ok=False,reason='cell_without_action')
    true_start_in_family=(t0==0 and any(
        cell['previous_lo'].subs(T,0)<=-1<=cell['previous_hi'].subs(T,0) and
        cell['current_lo'].subs(T,0)<=0<=cell['current_hi'].subs(T,0)
        for cell in cells))
    return dict(ok=True,cells=len(cells),edges=len(edges),t0=t0,
        all_time_invariant_family=True,
        true_start_infinite_survival_proven=true_start_in_family,
        scope=('all integer times t>=t0; original-start claim requires '
               't0=0 with (-1,0) in a certified cell'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate',type=Path)
    args=parser.parse_args()
    result=verify_uniform_induction(json.loads(
        args.certificate.read_text(encoding='utf-8')))
    print(json.dumps(result,indent=2))
    if not result['ok']:raise SystemExit(1)


if __name__=='__main__':main()
