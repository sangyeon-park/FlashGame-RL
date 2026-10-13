"""A complete no-go check for coarse uniform closed-grid extinction proofs.

At frame 179500 a previously verified true-start action prefix has both
angles strictly between -1/500 and 0. Any uniform grid of width at least
1/500 with zero as a grid boundary puts this reached point and (0,0) in
the same closed rectangle [-step,0]^2. The zero point survives every
future update by action zero. Therefore a sound backward outer-viability
grid retains that rectangle at every horizon H>=179500. Every exact edge
of the known prefix remains in the outer graph, so the true start cannot
be excluded by this grid family at any finite H. For H<179500 the known
prefix itself is already a survival witness.

This result is conditional on the pinned source action certificate having
been independently verified. It does not rule out finer or adaptive grids,
nor does it establish an infinite path from the true start.
"""

import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

from continue_exact_prefix import state_from_endpoint


def verify(certificate, source_path):
    if certificate.get('kind') != 'exact_uniform_grid_origin_alias_v1':
        raise ValueError('wrong certificate kind')
    if (certificate.get('source_horizon') != 179504 or
            certificate.get('alias_frame') != 179500 or
            certificate.get('maximum_absolute_angle') != '1/500' or
            certificate.get('source_sha256') !=
            'bba9a4edf30b02746ae31161ecb1db6cdb752b399b9506e70443e497c7dc9616'):
        return dict(ok=False, reason='wrong_claim')
    raw = Path(source_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != certificate['source_sha256']:
        return dict(ok=False, reason='source_hash_mismatch')
    source = json.loads(raw)
    if (source.get('kind') != 'exact_true_start_action_prefix_v1' or
            source.get('initial_pair') != ['-1', '0'] or
            source.get('q0') != '501/500' or
            source.get('horizon') != certificate['source_horizon'] or
            len(source.get('actions', [])) != 179504 or
            any(type(a) is not int or a not in (-1, 0, 1)
                for a in source['actions'])):
        return dict(ok=False, reason='source_metadata_mismatch')
    state = state_from_endpoint(source)
    for action in reversed(source['actions'][179500:]):
        state.rewind(action)
    if state.frame != 179500 or not all(
            -state.denominator < 500 * numerator < 0
            for numerator in (state.previous, state.current)):
        return dict(ok=False, reason='reached_pair_outside_origin_cell')
    if not all(1000 * numerator < -state.denominator
               for numerator in (state.previous, state.current)):
        return dict(ok=False, reason='adaptive_separating_cut_failed')

    # For any step >=1/500 with 190/step and 110/step integers, zero
    # is a grid boundary and [-step,0]^2 is an actual closed grid cell.
    # The exact reached point is interior to that same cell. Zero follows
    # zero forever, so each backward outer layer retains this cell.
    # The verified source prefix supplies exact edges back to the start;
    # sound outer propagation therefore also retains its start cells.
    for step in (F(1, 500), F(1), F(10)):
        if ((F(190) / step).denominator != 1 or
                (F(110) / step).denominator != 1 or
                not all(-step.numerator * state.denominator <
                        n * step.denominator < 0
                        for n in (state.previous, state.current))):
            return dict(ok=False, reason='representative_grid_check_failed')
    return dict(ok=True, alias_frame=179500,
                strict_pair_bounds=['-1/500 < previous < 0',
                                    '-1/500 < current < 0'],
                exact_cut_separating_reached_pair_from_origin='-1/1000',
                grid_family=('uniform closed cells, step >= 1/500, '
                             '190/step and 110/step integral'),
                backward_outer_extinction_certificate_possible=False,
                conditional_on_preverified_source=True,
                true_start_infinite_survival_proven=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    result = verify(json.loads(args.certificate.read_text(encoding='utf-8')),
                    args.source)
    print(json.dumps(result, indent=2))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
