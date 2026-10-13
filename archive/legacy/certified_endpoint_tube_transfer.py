"""Derive an endpoint-defined safety tube from a pinned verified path report.

The base transfer report was independently checked elsewhere. This verifier
pins its bytes and verifies the extra maximum-principle implication; it does
not replay the 180,000-step nominal path. The new tube contains states that
are safe under the recorded actions, not necessarily states reachable from
the original start.
"""

import argparse
import hashlib
import json
from pathlib import Path


def verify(certificate, base_path):
    if certificate.get('kind') != 'exact_endpoint_tube_from_transfer_v1':
        raise ValueError('wrong certificate kind')
    pinned = certificate.get('base_sha256')
    if not isinstance(pinned, str) or len(pinned) != 64:
        return dict(ok=False, reason='invalid_base_hash')
    raw = Path(base_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pinned:
        return dict(ok=False, reason='base_hash_mismatch')
    base = json.loads(raw)
    first, last, steps = (base.get(name) for name in
                          ('source_frame', 'target_frame', 'steps'))
    scale = certificate.get('margin_scale')
    lipschitz = base.get('per_step_supnorm_lipschitz_at_most')
    if (base.get('kind') != 'exact_reached_cycle_transfer_v1' or
            base.get('ok') is not True or
            base.get('full_cycle_finite_survival_proven') is not True or
            base.get('reached_center_inside_safe_tube') is not True or
            any(type(value) is not int for value in
                (first, last, steps, scale, lipschitz)) or
            first < 0 or last <= first or steps != last-first or
            scale < 1 or lipschitz < 2 or
            base.get('uniform_nominal_margin_at_least') != f'1/{scale}' or
            base.get('entry_square_radius') !=
                f'1/(2*{scale}*{lipschitz}**{steps})' or
            base.get('source_sha256') != certificate.get('source_sha256') or
            base.get('target_sha256') != certificate.get('target_sha256')):
        return dict(ok=False, reason='invalid_base_claim')
    # Every update has q_j=(500+first+j)/500>0, j=1,...,steps,
    # hence c_j=2+q_j/300>2.  For a prescribed action/wrap sequence,
    # differences obey d_j=c_j*d_(j-1)-d_(j-2).  If an interior positive
    # maximum exceeds both endpoint magnitudes, the recurrence yields
    # c_(j+1)*M=d_(j-1)+d_(j+1)<=2*M, contradiction. Apply to -d too.
    # Therefore |d_0|,|d_steps|<=mu imply |d_j|<=mu throughout.
    # The verified nominal path has safety margin >=mu, so its perturbed
    # candidate stays safe and uses the same wrap counts consistently.
    # The old square has supnorm radius mu/(2*L**steps); its endpoint
    # difference is <=mu/2, so that square lies inside this endpoint tube.
    return dict(
        ok=True, source_frame=first, target_frame=last, steps=steps,
        nominal_margin=f'1/{scale}',
        endpoint_tube=(
            f'source previous angle in [-110,80]; |d[0]|<=1/{scale}; '
            f'|A[{steps}]*d[0]-B[{steps}]*d[-1]|<=1/{scale}'),
        coefficients=(
            'A[-1]=0,A[0]=1,B[-1]=-1,B[0]=0; '
            'C[j]=(2+(500+source_frame+j)/150000)*C[j-1]-C[j-2]'),
        nominal_reached_center_in_tube=True,
        finite_cycle_endpoint_tube_proven_given_verified_base=True,
        contains_prior_lipschitz_square=True,
        all_k_induction_proven=False,
        conditional_on_preverified_base_report=True,
        arbitrary_tube_point_reachability_proven=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path)
    parser.add_argument('base', type=Path)
    args = parser.parse_args()
    certificate = json.loads(args.certificate.read_text(encoding='utf-8'))
    result = verify(certificate, args.base)
    print(json.dumps(result, indent=2))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
