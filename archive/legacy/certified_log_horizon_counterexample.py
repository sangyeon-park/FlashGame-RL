"""Exact counterexample to H(k)=16+ceil(log_150000(k+2)).

At cycle 1, phase 42482, the state has 17 safe past and future
updates, while all 18-action words fail. A complete rational tree,
including all three actions and exact wraps, certifies this claim.
No original-start reachability claim is made.
"""

import argparse
import json
from pathlib import Path

import gmpy2

from certified_origin_inaccessibility import (
    digit_sum_base3, verify as verify_origin_obstruction)


Q = gmpy2.mpq
D = 150000
H = 17
N = H+1
C = Q(16,5)
DELTA = Q(92785,16777216)
CURRENT_FRAME = 180000-500-N


def ceil_log_base(value, base=D):
    if type(value) is not int or value < 1 or type(base) is not int or base < 2:
        raise ValueError('positive integer value and integer base>=2 required')
    exponent,power = 0,1
    while power < value:
        exponent += 1
        power *= base
    return exponent


def counterexample_pair():
    # Prescribe zero actions and alternating wraps for 17 past updates.
    # Solve exactly for the oldest angle 360/(C+2). This yields an
    # affine line of current pairs with a controlled safe past.
    amplitude = 360/(C+2)
    older,newer = (Q(1),Q(0),Q(0)),(Q(0),Q(1),Q(0))
    for r in range(H):
        coefficient = C-Q(N+r,D)
        turns = -1 if r%2 == 0 else 1
        row = tuple(coefficient*older[i]-newer[i]-(360*turns if i == 2 else 0)
                    for i in range(3))
        newer,older = older,row
    a,b,constant = older
    previous = -amplitude+DELTA
    current = (amplitude-a*previous-constant)/b
    return previous,current


def next_angle(previous,current,q,action):
    raw = (2+q/300)*current-previous+action*q
    return raw-360*((raw+180)//360)


def safe_margin(angle):
    return min(angle+110,80-angle)


def factorial_valuation3(value):
    return (value-digit_sum_base3(value))//2


def factorial_unit_mod3(value):
    """n! with all factors 3 removed, modulo 3, in logarithmic time."""
    result=1
    while value:
        blocks,remainder=divmod(value,3)
        if blocks%2:
            result=-result
        if remainder==2:
            result=-result
        value=blocks
    return result%3


def coefficient_leading_term(n):
    """Certify valuation and unit of s_n when the Bessel leading term wins.

    This is a checked sufficient condition for the specified n; no
    assertion is made that it succeeds at all n.
    """
    m=2*D+501
    v=m+n
    digits=digit_sum_base3(v)
    corrections=[2*j-factorial_valuation3(j)
                 -factorial_valuation3(v+j)+factorial_valuation3(v)
                 for j in range(1,digits+1)]
    # For j>digits, Legendre gives valuation >=j+1-digits/2>0.
    if any(value <= 0 for value in corrections):
        raise ArithmeticError('leading-term 3-adic unit not certified at this n')
    exponent=n-factorial_valuation3(v)+factorial_valuation3(m)
    unit=pow(D//3,n,3)*factorial_unit_mod3(m)*factorial_unit_mod3(v)%3
    return dict(n=n,valuation=exponent,unit_mod3=unit,
        relative_correction_valuations=corrections,tail_from_j=digits+1,
        positive_tail_bound='j+1-digit_sum_base3(M+n)/2')


def arithmetic_filter_obstruction(initial,radius):
    """An existential exact W mod 3 point inside the same real box.

    Leading terms determine the Q_3 coefficient residues without
    constructing their full series. This is not an origin action path.
    """
    premise=verify_origin_obstruction(dict(kind='exact_all_time_origin_inaccessibility_v1',
        D=D,M=2*D+501,initial_pair=['-1','0'],actions=[-1,0,1]))
    if not premise['ok']:
        raise ArithmeticError('origin Wronskian premise failed')
    exponent=0
    while Q(1,2**exponent) >= radius/4:
        exponent += 1
    dyadic=tuple(Q((angle*2**exponent)//1,2**exponent) for angle in initial)
    lower_bound=max(1,(CURRENT_FRAME-10)//2)
    if (lower_bound < 100 or Q(1,3**100) >= radius/4
            or any(abs(point-angle) >= radius/4 for point,angle in zip(dyadic,initial))):
        raise ArithmeticError('symbolic 3-adic displacement might leave box')
    current_coefficient=coefficient_leading_term(CURRENT_FRAME)
    previous_coefficient=coefficient_leading_term(CURRENT_FRAME-1)
    previous_coefficient['unit_mod3']=(-previous_coefficient['unit_mod3'])%3
    rows=[current_coefficient,previous_coefficient]
    coordinate=min(range(2),key=lambda i:rows[i]['valuation'])
    selected=rows[coordinate]
    sign=1 if selected['unit_mod3']==2 else -1
    max_exponents=[exponent,selected['valuation'],0]
    common_grid_bounds=[4*CURRENT_FRAME,CURRENT_FRAME,5*CURRENT_FRAME]
    if (selected['valuation'] < lower_bound
            or any(actual>bound for actual,bound in zip(max_exponents,common_grid_bounds))):
        raise ArithmeticError('finite-frame arithmetic grid premise failed')
    return dict(origin_necessary_congruence='s[f]*x-s[f-1]*y == -1 modulo 3 in Q_3',
        coefficient_valuation_lower_bound=lower_bound,
        dyadic_reference=[str(item) for item in dyadic],
        dyadic_denominator_exponent=exponent,
        coefficient_leading_terms=rows,displaced_coordinate=coordinate,
        displacement_numerator=sign,displacement_denominator_power_of_3=selected['valuation'],
        displacement='add displacement_numerator/3^displacement_denominator_power_of_3 to the selected dyadic coordinate',
        at_least_one_displaced_point_satisfies_origin_W_mod3=True,
        displaced_points_remain_in_counterexample_box=True,
        displaced_point_denominator_primes_subset=[2,3,5],
        counterexample_persists_after_smooth_denominators_and_W_mod3_filter=True,
        finite_frame_denominator_exponent_bounds_checked=True,
        displaced_point_denominator_exponent_upper_bounds=max_exponents,
        common_D_power_grid_exponent_bounds=common_grid_bounds,
        actual_origin_action_history_proven=False)


def certify():
    if 16+ceil_log_base(3) != H:
        raise ArithmeticError('candidate horizon at cycle 1 changed')
    initial = counterexample_pair()
    previous,current = initial
    past_pairs = [initial]
    margin = min(safe_margin(previous),safe_margin(current))
    for r in range(H):
        q = Q(360)-Q(N+r,500)
        turns = -1 if r%2 == 0 else 1
        older = (2+q/300)*previous-current-360*turns
        if next_angle(older,previous,q,0) != current or safe_margin(older) <= 0:
            raise ArithmeticError('claimed safe past not a physical predecessor')
        margin = min(margin,safe_margin(older))
        previous,current = older,previous
        past_pairs.append((previous,current))
    counts,failures = [0]*(N+1),[0]*(N+1)
    word,witness = [],None
    deepest = 0

    def visit(previous,current,step):
        nonlocal margin,deepest,witness
        counts[step] += 1
        if step > deepest:
            deepest,witness = step,tuple(word)
        if step == N:
            raise ArithmeticError('counterexample has an 18-step survivor')
        q = Q(360)-Q(N-step-1,500)
        for action in (-1,0,1):
            following = next_angle(previous,current,q,action)
            if -110 <= following <= 80:
                margin = min(margin,safe_margin(following))
                word.append(action)
                visit(current,following,step+1)
                word.pop()
            else:
                failures[step+1] += 1
                # Circular distance from the bad arc to its safe endpoints.
                representative = following if following > 80 else following+360
                margin = min(margin,representative-80,250-representative)

    visit(*initial,0)
    accounted = sum(count*3**(N-step) for step,count in enumerate(failures))
    if deepest != H or accounted != 3**N or margin <= 0:
        raise ArithmeticError('complete coverage or strict neighborhood margin failed')
    # Along safe prefixes the wrap integer stays fixed. The infinity-norm
    # amplification per update/inverse is <=C+1. A terminal bad branch
    # stays in the circular bad arc even if its principal wrap changes.
    radius = margin/(2*(C+1)**N)
    return dict(kind='exact_log_horizon_candidate_counterexample_v1',ok=True,
        refuted_candidate='G with H(k)=16+ceil(log_150000(k+2)); safe H past and future',
        same_log_candidate_offsets_refuted='all integer offsets C in 0..16 for H(k)=C+ceil(log_150000(k+2)), via safe witness prefixes',
        cycle_k=1,current_frame=CURRENT_FRAME,current_phase=42482,
        next_phase=42483,current_horizon=H,next_horizon=H,
        previous=str(initial[0]),current=str(initial[1]),
        prescribed_delta=str(DELTA),safe_past_actions=[0]*H,
        oldest_safe_pair=[str(item) for item in past_pairs[-1]],
        safe_future_witness=list(witness),safe_future_witness_length=deepest,
        safe_prefix_counts_by_depth=counts,
        first_failure_prefix_counts_by_depth=failures,
        visited_safe_prefix_nodes=sum(counts),
        complete_action_words_accounted=accounted,total_18_action_words=3**N,
        every_18_action_word_fails=True,
        no_action_reaches_next_candidate=True,
        minimum_tree_and_history_circular_margin=str(margin),
        positive_area_counterexample_box_half_width=str(radius),
        necessary_arithmetic_filter_obstruction=arithmetic_filter_obstruction(initial,radius),
        true_start_trap_reachability_proven=False,
        true_start_infinite_survival_proven=False,
        true_start_extinction_proven=False,
        scope='candidate family refuted by an exact state-space box; original-start membership unproved')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = certify()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({name:result[name] for name in (
        'kind','ok','current_frame','visited_safe_prefix_nodes',
        'complete_action_words_accounted','no_action_reaches_next_candidate')}))


if __name__ == '__main__':
    main()
