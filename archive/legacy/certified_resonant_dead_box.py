"""A positive-area two-step dead box at every resonant center.

For m>=1 put C=180000*m+2 and x0=-150/C. Immediately before the
update q=360*(150000*m)-1/500, every state satisfying

    |x-x0| <= 34/C,  |y| <= 34/(C*C)

is safe and has three safe first actions. At the next update all three
second actions have a pre-wrap representative in (80,250), which wraps
outside the safe interval, hence every two-step word fails.
The box is a state-space fact. The later history filter in
certified_dead_box_history_filter.py proves that this entire box has no
safe immediate predecessor and cannot occur in a true-start safe history.
"""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path


def box(m):
    if type(m) is not int or m < 1:
        raise ValueError('positive integer m required')
    C = 180000*m + 2
    center = -F(150, C)
    rx = F(34, C)
    ry = F(34, C*C)
    return dict(m=m, k=150000*m, coefficient=C,
                previous=[str(center-rx), str(center+rx)],
                current=[str(-ry), str(ry)],
                x_center=str(center), x_radius=str(rx), y_radius=str(ry))


def verify(certificate):
    if certificate.get('kind') != 'exact_all_m_two_step_dead_box_v1':
        raise ValueError('wrong certificate kind')
    if (type(certificate.get('m0')) is not int or certificate['m0'] < 1 or
            certificate.get('k_multiplier') != 150000 or
            certificate.get('C_slope') != 180000 or
            certificate.get('C_intercept') != 2 or
            certificate.get('radius_numerator') != 34):
        return dict(ok=False, reason='wrong_box_family')
    C = 180000*certificate['m0']+2
    rx, ry = F(34, C), F(34, C*C)
    # At q=360k-1/500, c_previous=C-1/150000<C.
    # The nominal first angle for a is 150/C-a/500. A perturbation
    # changes it by delta_z=c_previous*delta_y-delta_x, with
    # |delta_z|<C*ry+rx=68/C.
    max_source_x = F(150, C)+rx
    max_first = F(150, C)+F(1, 500)+F(68, C)
    if max_source_x >= 80 or ry >= 80 or max_first >= 80:
        return dict(ok=False, reason='source_or_first_step_not_uniformly_safe')
    # At q=360k, actions add a multiple of 360; the nominal second
    # angle is 150-a/250. The perturbation is C*delta_z-delta_y,
    # strictly smaller than 68+34/C^2 in magnitude. All raw
    # representatives in (80,250) wrap outside the safe [-110,80].
    deviation = F(68)+ry
    if (F(150)-F(1, 250)-deviation <= 80 or
            F(150)+F(1, 250)+deviation >= 250):
        return dict(ok=False, reason='center_output_could_be_safe')
    # Every upper bound above decreases as C increases; checking m0
    # therefore proves the entire m>=m0 family.
    return dict(ok=True, m0=certificate['m0'],
                box_formula='|x+150/C|<=34/C, |y|<=34/C^2, C=180000m+2',
                first_actions_all_safe=True,
                all_two_step_words_fail=True,
                positive_area=True,
                true_start_reachable_set_contained_in_box_proven=False,
                true_start_extinction_proven=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path)
    parser.add_argument('--example-m', type=int)
    args = parser.parse_args()
    result = verify(json.loads(args.certificate.read_text(encoding='utf-8')))
    if args.example_m is not None:
        result['example'] = box(args.example_m)
    print(json.dumps(result, indent=2))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
