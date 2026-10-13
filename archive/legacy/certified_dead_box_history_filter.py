"""All-m backward history filter for the resonant two-step dead boxes.

The old center-150/radius-34 box has NO safe immediate predecessor, so its
intersection with the true-start safe reachable set is empty. A smaller
center-90/radius-4 dead box DOES have safe immediate predecessors, showing
that this filter alone does not make every reached state indefinitely safe.
Neither family asserts reachability from the original start.
"""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path


def family_box(m, center, radius):
    if type(m) is not int or m < 1:
        raise ValueError('m>=1 required')
    C = 180000*m+2
    return dict(m=m, k=150000*m, C=C,
        previous=[-F(center+radius, C), -F(center-radius, C)],
        current=[-F(radius, C*C), F(radius, C*C)])


def verify():
    C0 = 180002
    families = []
    for center, radius, history_safe in ((150, 34, False), (90, 4, True)):
        # At q=360k-2/500 the unique candidate previous angle modulo 360
        # is rho=(C-2/150000)*x-y-a/250. For every point in the box,
        # |rho+center| <= radius + (center+radius)/(75000*C)
        #                         + radius/C^2 + 1/250.
        # This bound decreases as C grows; C>=C0 for every m>=1.
        backward_radius = (F(radius) + F(center+radius, 75000*C0)
                           + F(radius, C0*C0) + F(1, 250))
        backward_lo, backward_hi = -center-backward_radius, -center+backward_radius
        if history_safe:
            if not -110 < backward_lo <= backward_hi < 80:
                raise ArithmeticError('safe predecessor bound failed')
        else:
            # Adjacent safe copies are [-470,-280] and [-110,80].
            if not -280 < backward_lo <= backward_hi < -110:
                raise ArithmeticError('predecessor exclusion bound failed')
        first_radius = F(center+2*radius, C0)+F(1,500)
        second_radius = F(2*radius)+F(radius,C0*C0)+F(1,250)
        if not first_radius < 80 or not 80 < center-second_radius <= center+second_radius < 250:
            raise ArithmeticError('two-step death bound failed')
        families.append(dict(center_numerator=center, radius_numerator=radius,
            box_formula=f'|x+{center}/C|<={radius}/C, |y|<={radius}/C^2',
            inverse_representative_interval=[str(backward_lo), str(backward_hi)],
            all_two_step_action_words_fail=True,
            safe_immediate_predecessors_exist=history_safe,
            disjoint_from_true_start_safe_reachable_set_proven=not history_safe,
            true_start_reachability_proven=False))
    return dict(kind='exact_all_m_dead_box_history_filter_v1', ok=True,
        m_range='all integers m>=1', k='150000*m', C='180000*m+2',
        source_phase='immediately before q=360*k-1/500',
        predecessor_update_q='360*k-2/500', families=families,
        original_dead_box_is_unreachable_from_any_safe_history=True,
        infinite_survival_proven=False, true_start_extinction_proven=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
