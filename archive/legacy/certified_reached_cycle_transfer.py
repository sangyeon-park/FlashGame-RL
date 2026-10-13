"""Certify a positive-width, finite cycle tube around a reached exact path.

The target action certificate supplies the nominal path.  A strict uniform
angular margin mu and a per-step supnorm Lipschitz bound L imply that the
square of radius mu/(2*L**N) around its reached source state stays safe for N
steps under the same actions.  This is a one-cycle result, not an invariant.
"""

import argparse
import hashlib
import json
from pathlib import Path

from continue_exact_prefix import state_from_endpoint, fast_pair
from audit_exact_action_prefix import verify_exact_action_prefix_integer


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_transfer(source, target, scale, lipschitz=6,
                    verify_full_target=False):
    if (source.get('kind')!='exact_true_start_action_prefix_v1' or
            target.get('kind')!='exact_true_start_action_prefix_v1' or
            source.get('initial_pair')!=['-1','0'] or
            target.get('initial_pair')!=['-1','0'] or
            source.get('q0')!='501/500' or target.get('q0')!='501/500'):
        return dict(ok=False,reason='wrong_source_or_target_kind')
    first,last=source['horizon'],target['horizon']
    if (type(first) is not int or type(last) is not int or first>=last or
            len(source['actions'])!=first or len(target['actions'])!=last or
            target['actions'][:first]!=source['actions']):
        return dict(ok=False,reason='nonmatching_action_prefix')
    if type(scale) is not int or scale<1 or type(lipschitz) is not int or lipschitz<2:
        return dict(ok=False,reason='invalid_bounds')
    if verify_full_target and not verify_exact_action_prefix_integer(target)['ok']:
        return dict(ok=False,reason='target_action_certificate_failed')
    # A = 2+q/300, so the angle-pair supnorm row sum is A+1.
    if 3*150000+500+last > 150000*lipschitz:
        return dict(ok=False,reason='lipschitz_bound_too_small')
    state=state_from_endpoint(source)
    entry_pair=fast_pair(state)
    entry_denominator=state.denominator
    if any(min(value+110*entry_denominator,
               80*entry_denominator-value)*scale < entry_denominator
           for value in (state.previous,state.current)):
        return dict(ok=False,reason='entry_margin_bound_failed')
    for frame in range(first+1,last+1):
        action=target['actions'][frame-1]
        choice=state.next_for_action(action)
        if choice is None:
            return dict(ok=False,reason='unsafe_nominal_action',frame=frame)
        _,following,margin=choice
        if margin*scale < 150000*state.denominator:
            return dict(ok=False,reason='margin_bound_failed',frame=frame)
        state.advance(following)
    for actual,record in zip((state.previous,state.current),
                             target['final_pair_hex']):
        numerator=int(record['numerator'],16)
        denominator=int(record['denominator'],16)
        if actual*denominator != numerator*state.denominator:
            return dict(ok=False,reason='endpoint_mismatch')
    steps=last-first
    return dict(ok=True,source_frame=first,target_frame=last,
        steps=steps,entry_pair_approx=entry_pair,
        exit_pair_approx=fast_pair(state),
        uniform_nominal_margin_at_least=f'1/{scale}',
        per_step_supnorm_lipschitz_at_most=lipschitz,
        entry_square_radius=f'1/(2*{scale}*{lipschitz}**{steps})',
        reached_center_inside_safe_tube=True,
        full_cycle_finite_survival_proven=True,
        all_k_induction_proven=False,
        scope='one finite exact cycle; source reachability comes from the separately verified action certificate')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('target',type=Path)
    parser.add_argument('--scale',type=int,default=1000000)
    parser.add_argument('--lipschitz',type=int,default=6)
    parser.add_argument('--verify-full-target',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=json.loads(args.source.read_text(encoding='utf-8'))
    target=json.loads(args.target.read_text(encoding='utf-8'))
    result=verify_transfer(source,target,args.scale,args.lipschitz,
                           args.verify_full_target)
    result.update(kind='exact_reached_cycle_transfer_v1',
                  source_sha256=digest(args.source),target_sha256=digest(args.target))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    if not result['ok']:raise SystemExit(1)


if __name__=='__main__':main()
