"""All finite horizons: exact delayed traps at unbounded resonant cycles.

For EVERY integer N>=16 and t>=1, a positive-area neighborhood admits
N-1 safe zero-action past and future steps but EVERY N-action word fails
at or before its last step. A 16-step exact cone argument, not finite
sampling of N or t, proves the last assertion.

This refutes the candidate 'H safe past steps and H feasible future steps'
for every fixed finite H. It does NOT prove that the original start reaches
these traps, nor does it decide original-start infinite survival.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
import json
from pathlib import Path

import gmpy2


D = 150000
MIN_N = 16
TARGET = 165
BASE_COEFFICIENT = F(-2,5)
PERTURBATION_BOUND = F(1,100)
CONE_SUM_BOUND = F(11,10)
COMMON_CONE_BOUND = F(169,2)


def resonance_depth(cycle_k):
    """Largest r with D^r dividing k+2; D is composite, not a prime."""
    if type(cycle_k) is not int or cycle_k < 1:
        raise ValueError('positive integer cycle index required')
    value,depth = cycle_k+2,0
    while value % D == 0:
        value //= D
        depth += 1
    return depth


@dataclass(frozen=True)
class Trap:
    horizon: int
    cycle_k: int
    center_coefficient: object
    source_frame: int
    current: object
    radius: object


def instance(n, multiplier=1):
    # Small N are also useful for independent arithmetic checks. The
    # all-horizon theorem asserted below is N>=16.
    if type(n) is not int or n < 1 or type(multiplier) is not int or multiplier < 1:
        raise ValueError('positive integer horizon and multiplier required')
    power = D**(n-1)*multiplier
    k = 150000*power-2
    coefficient = gmpy2.mpq(180000*power)-gmpy2.mpq(2,5)
    previous,current = gmpy2.mpq(0),gmpy2.mpq(1)
    for j in range(1,n+1):
        following = (coefficient-gmpy2.mpq(n-j,D))*current-previous
        previous,current = current,following
    initial = gmpy2.mpq(TARGET)/current
    radius = 1/(100*(coefficient+2)**n)
    return Trap(n,k,coefficient,180000*k-500-n,initial,radius)


def backward_error_rows(length=16):
    """e[N-r]=A_r*E+B_r*e[N-1]+sum_s coefficients_s*a[N-s].

    E is the unwrapped last error. Coefficients of the last r steps are
    -2/5-s/D, independent of the total horizon N and cycle multiplier t.
    """
    rows = [(F(1),F(0),{}),(F(0),F(1),{})]
    for r in range(2,length+1):
        coefficient = BASE_COEFFICIENT-F(r-2,D)
        previous,older = rows[-1],rows[-2]
        forcing = {s:coefficient*previous[2].get(s,0)-older[2].get(s,0)
                   for s in set(previous[2]) | set(older[2])}
        forcing[r-2] = forcing.get(r-2,0)-F(r-2,500)
        rows.append((coefficient*previous[0]-older[0],
                     coefficient*previous[1]-older[1],forcing))
    return tuple(rows)


def exact_cone(sign, first, second, rows):
    a,b = rows[first],rows[second]
    determinant = a[0]*b[1]-a[1]*b[0]
    if determinant == 0:
        raise ArithmeticError('singular past-direction pair')
    weight1,weight2 = sign*b[1]/determinant,-sign*a[1]/determinant
    if weight1 < 0 or weight2 < 0:
        raise ArithmeticError('cone weights are not nonnegative')
    if (weight1*a[0]+weight2*b[0] != sign or
            weight1*a[1]+weight2*b[1] != 0):
        raise ArithmeticError('cone does not exactly represent the last direction')
    forcing_bound = sum(abs(weight1*a[2].get(s,0)+weight2*b[2].get(s,0))
                        for s in set(a[2]) | set(b[2]))
    weight_sum = weight1+weight2
    bound = 80*weight_sum+forcing_bound
    if weight_sum > CONE_SUM_BOUND or bound >= COMMON_CONE_BOUND:
        raise ArithmeticError('uniform cone bound failed')
    return dict(sign=sign, past_indices=[first,second],
        weights=[str(weight1),str(weight2)], weight_sum=str(weight_sum),
        forcing_bound=str(forcing_bound), last_error_upper_bound=str(bound))


def uniform_proof():
    rows = backward_error_rows()
    cones = [exact_cone(1,7,11,rows),exact_cone(-1,5,16,rows)]
    # For safe recent states |e|<=110.02. The effective next angle
    # before the final step has magnitude <=.02+1.5*110.02+.03<180.
    # Thus no effective wrap contaminates these exact backward rows.
    raw_bound = F(2,100)+F(3,2)*F(11002,100)+F(3,100)
    if abs(BASE_COEFFICIENT)+F(14,D) >= F(1,2) or raw_bound >= 180:
        raise ArithmeticError('recent no-wrap hypothesis failed')
    final_radius = COMMON_CONE_BOUND+(1+CONE_SUM_BOUND)*PERTURBATION_BOUND
    if not 80 < TARGET-final_radius <= TARGET+final_radius < 250:
        raise ArithmeticError('final representative might be safe')
    # D^(N-1)>=N^2 for every N>=1, since D>=4 and
    # 4*N^2 >= (N+1)^2. Put B=C-1-N/D; A_N>=B^N.
    # B>179998*N^2 and B-(N-1)*(2+N/D)>179995*N^2.
    # Thus (C+1)^(N-1)*165/B^N<165/(179995*N^2)<.01.
    # Retaining N/D here is essential when N itself exceeds D.
    if (D < 4 or F(2)-F(7,5)-F(1,D) <= 0 or
            F(5)-F(2)-F(1,D) <= 0 or
            F(TARGET,179995) >= PERTURBATION_BOUND):
        raise ArithmeticError('nominal history/first-angle bound failed')
    if F(180000)-F(2,5)-F(2,D) <= 2:
        raise ArithmeticError('the oldest history update has nonpositive q')
    if D % 5 or 180000 != 360*500:
        raise ArithmeticError('universal error-denominator divisibility failed')
    return dict(kind='exact_all_horizon_delayed_trap_family_v1',ok=True,
        horizon_range='all integers N>=16',multiplier_range='all integers t>=1',
        resonance_cycles='k=150000*150000^(N-1)*t-2',
        actual_center_coefficient='C=180000*150000^(N-1)*t-2/5',
        source_frame='180000*k-500-N',source_pair='(0,165/A_N)',
        nominal_recurrence='A[-1]=0,A[0]=1; A[j]=(C-(N-j)/150000)A[j-1]-A[j-2]',
        error_lattice='normalized e[j] belongs to (1/(500*150000^(j-1)))*Z, 1<=j<N',
        effective_error_recurrence=(
            'e[j]=(-2/5-(N-j)/150000)e[j-1]-e[j-2]-a[j]*(N-j)/500-360*v[j], j<N'),
        final_unwrapped_error='E=(-2/5)*e[N-1]-e[N-2]; final representative=165+d[N]+E',
        nominal_growth_lower_bound='B=C-1-N/150000>179998*N^2',
        nominal_history_norm_bound='165/(179995*N^2)',
        recent_steps_used=16,recent_no_wrap_raw_bound=str(raw_bound),cones=cones,
        common_last_error_bound=str(COMMON_CONE_BOUND),
        perturbed_final_representative_bounds=[str(TARGET-final_radius),str(TARGET+final_radius)],
        minimum_final_bad_arc_margin=str(85-final_radius),
        neighborhood_half_width='1/(100*(C+2)^N)',
        safe_zero_action_past_steps='N-1',safe_zero_action_future_steps='N-1',
        every_N_action_word_fails_at_or_before_last_step=True,
        neighborhood_has_positive_area=True,
        candidate_history_and_future_H_invariance_refuted_for_H='EVERY fixed finite integer H>=1',
        candidate_counterexample_choice='N=max(16,H+1), then follow zero actions for N-H-1 steps',
        resonance_depth_variable='R(k)=max{r:150000^r divides k+2}',
        counterexample_cycles_have_depth_at_least_N=True,
        minimum_multiplier_delay_relation='t=1 implies k+2=150000^N, so R(k)=N',
        true_start_trap_reachability_proven=False,
        true_start_infinite_survival_proven=False,true_start_extinction_proven=False,
        scope='uniform state-space counterexamples to bounded-window induction; original-start membership not asserted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    report = uniform_proof()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()

