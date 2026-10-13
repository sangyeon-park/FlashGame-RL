"""An exact all-m obstruction to universal two-step center recovery.

At k=150000*m (m>=1), a safe state exists immediately before the update
q=360k-1/500 whose every action is safe for one step but whose next state
at q=360k is unsafe for every action. This is a state-space obstruction,
not a claim that the original start reaches the constructed state.

For the infinite subfamily m=12*r+1, the same obstruction holds from the
fixed state (-1/1200,0), whose denominator uses only primes in the model.
"""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path


def instance(m):
    if type(m) is not int or m < 1:
        raise ValueError('positive integer m required')
    k = 150000*m
    center_coefficient = 2 + F(6*k, 5)
    previous = -F(150, center_coefficient)
    current = F(0)
    first_angles = {}
    second_angles = {}
    for action in (-1, 0, 1):
        # q_previous=360k-1/500, so its action impulse is -a/500 mod 360.
        first = -previous-F(action, 500)
        second = center_coefficient*first
        # At q=360k the second action adds a multiple of 360.
        assert second == F(150)-F(action, 250)-360*m*action
        wrapped = F(150)-F(action, 250)
        first_angles[str(action)] = str(first)
        second_angles[str(action)] = str(wrapped)
        assert -110 <= first <= 80
        assert 80 < wrapped < 180
    return dict(k=k, initial_pair=[str(previous), str(current)],
                first_angles=first_angles, center_angles=second_angles)


def fixed_state_instance(r):
    if type(r) is not int or r < 0:
        raise ValueError('nonnegative integer r required')
    m = 12*r+1
    k = 150000*m
    coefficient = 180000*m+2
    first_angles = {}
    center_angles = {}
    for action in (-1, 0, 1):
        first = F(1, 1200)-F(action, 500)
        center = F(150)+F(1, 600)-F(action, 250)
        assert coefficient*first-center == 360*(5*r- action*m)
        assert -110 <= first <= 80 and 80 < center < 180
        first_angles[str(action)] = str(first)
        center_angles[str(action)] = str(center)
    return dict(k=k, m=m, initial_pair=['-1/1200', '0'],
                first_angles=first_angles, center_angles=center_angles)


def verify(certificate):
    if certificate.get('kind') != 'exact_all_m_two_step_center_resonance_v1':
        raise ValueError('wrong certificate kind')
    if (certificate.get('k_multiplier') != 150000 or
            certificate.get('fixed_state_m_modulus') != 12 or
            certificate.get('fixed_state_m_residue') != 1 or (
            type(certificate.get('m0')) is not int or
            certificate['m0'] < 1)):
        return dict(ok=False, reason='wrong_resonance_family')
    # For k=150000m, c_center=180000m+2 and
    # c_center/500=360m+1/250. The selected source is safe because
    # |x|=150/c_center<1. Its first successors are
    # 150/c_center-a/500, all within (-1,1). At the center every
    # action b contributes b*360k, so the three possible outputs are
    # 150-a/250, all in (80,180), hence unsafe.
    m0 = certificate['m0']
    minimum_coefficient = 180000*m0+2
    if (F(150, minimum_coefficient) >= 1 or
            F(150, minimum_coefficient)+F(1, 500) >= 1 or
            F(150)-F(1, 250) <= 80 or
            F(150)+F(1, 250) >= 180):
        return dict(ok=False, reason='uniform_bounds_failed')
    if (F(1, 1200)-F(1, 500) <= -110 or
            F(1, 1200)+F(1, 500) >= 80 or
            F(150)+F(1, 600)-F(1, 250) <= 80 or
            F(150)+F(1, 600)+F(1, 250) >= 180):
        return dict(ok=False, reason='fixed_state_bounds_failed')
    return dict(ok=True, m0=m0, k_family='150000*m',
                safe_source_exists_for_every_m=True,
                all_two_step_action_words_fail_from_source=True,
                fixed_D_smooth_source_subfamily='m=12r+1, r>=0, source=(-1/1200,0)',
                true_start_reachability_proven=False,
                finite_extinction_of_true_start_proven=False,
                scope='counterexample to universal two-step recovery at infinitely many centers')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path)
    parser.add_argument('--example-m', type=int)
    parser.add_argument('--example-r', type=int)
    args = parser.parse_args()
    certificate = json.loads(args.certificate.read_text(encoding='utf-8'))
    result = verify(certificate)
    if args.example_m is not None:
        result['example'] = instance(args.example_m)
    if args.example_r is not None:
        result['fixed_state_example'] = fixed_state_instance(args.example_r)
    print(json.dumps(result, indent=2))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
