"""Symbolic all-k certificate for the entire 85,000-update control gap.

The result is conditional: a very small zero-centered entrance box crosses
each hard gap with action zero.  It does not establish that the true start
reaches those boxes or that their exits return to the next entrance box.
"""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path


def verify(certificate):
    if certificate.get('kind') != 'exact_all_k_full_gap_zero_bridge_v1':
        raise ValueError('wrong certificate kind')
    k0 = certificate.get('k0')
    hard_steps = certificate.get('hard_steps')
    easy_steps = certificate.get('easy_steps')
    slope = certificate.get('growth_slope')
    intercept = certificate.get('growth_intercept')
    exponent = certificate.get('entrance_exponent')
    if (any(type(value) is not int for value in
            (k0, hard_steps, easy_steps, slope, intercept, exponent)) or
            k0 < 1 or hard_steps != 85000 or easy_steps != 95000 or
            exponent != hard_steps):
        return dict(ok=False, reason='invalid_phase_or_exponent')
    # The hard updates have q=360k-85+j/500, j=1,...,85000.
    if F(hard_steps, 500) != 170 or F(easy_steps, 500) != 190:
        return dict(ok=False, reason='wrong_q_phase_lengths')
    # For a zero-action step on |x|,|y|<=R, the raw next angle obeys
    # |z| <= (3+q/300)R.  This factor is largest at q=360k+85.
    maximum_growth_slope = F(6, 5)
    maximum_growth_intercept = F(197, 60)
    gap_slope = F(slope) - maximum_growth_slope
    gap_at_k0 = F(slope*k0+intercept) - (
        maximum_growth_slope*k0+maximum_growth_intercept)
    bound_at_k0 = slope*k0+intercept
    if gap_slope < 0 or gap_at_k0 < 0 or bound_at_k0 < 1:
        return dict(ok=False, reason='growth_bound_not_uniform')
    # The final radius is B(k)^0=1; every earlier radius B(k)^(j-H)
    # is <=1, so no wrap occurs and each angle remains safely in [-1,1].
    # The next entrance radius is B(k+1)^(-H).  An area-preserving,
    # injective fixed-action map has preimage area at most the target area.
    # There are 3^easy_steps action words; their union cannot cover the
    # four-square-degree exit box when this exact inequality holds.
    next_bound = slope*(k0+1)+intercept
    if next_bound < 1 or pow(3, easy_steps) >= pow(next_bound, 2*hard_steps):
        return dict(ok=False, reason='volume_obstruction_not_proven')
    return dict(ok=True, k0=k0, hard_steps=hard_steps,
        easy_steps=easy_steps, entrance_radius=f'({slope}k+{intercept})^-{hard_steps}',
        all_k_hard_gap_crossing_proven=True,
        full_cycle_induction_proven=False,
        true_start_entrance_proven=False,
        uniform_recovery_of_exit_unit_box_disproven=True,
        scope=('every point in the shrinking entrance box crosses the full '
               'hard gap under action zero; not every point in the exit unit '
               'box can reach the next shrinking entrance box'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path)
    args = parser.parse_args()
    result = verify(json.loads(args.certificate.read_text(encoding='utf-8')))
    print(json.dumps(result, indent=2))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
