"""Continue a certified finite prefix from its exact rational endpoint.

This searches only one path.  A saved result remains a finite witness and is
independently replayed with verify_reachability_certificate.py.
"""

import argparse
import json
import time
from math import lcm
from pathlib import Path

from exact_integer_walk import State


def state_from_endpoint(source):
    if (source.get('kind') != 'exact_true_start_action_prefix_v1' or
            source.get('q0') != '501/500' or
            source.get('initial_pair') != ['-1', '0'] or
            source.get('horizon') != len(source.get('actions', []))):
        raise ValueError('invalid source prefix')
    pair = source['final_pair_hex']
    pn, pd = int(pair[0]['numerator'], 16), int(pair[0]['denominator'], 16)
    cn, cd = int(pair[1]['numerator'], 16), int(pair[1]['denominator'], 16)
    denominator = lcm(pd, cd)
    return State(source['horizon'], pn*(denominator//pd),
                 cn*(denominator//cd), denominator)


def fast_pair(state):
    shift = max(0, state.denominator.bit_length()-70)
    denominator = state.denominator >> shift
    return [float((state.previous >> shift)/denominator),
            float((state.current >> shift)/denominator)]


def continue_prefix(source, target_frame, progress_every=0, max_seconds=None):
    state = state_from_endpoint(source)
    if target_frame < state.frame:
        raise ValueError('target before source endpoint')
    actions = list(source['actions'])
    start = time.monotonic()
    dead_end = False
    while state.frame < target_frame:
        choices = state.candidates()
        if not choices:
            dead_end = True
            break
        action, following, _ = max(choices, key=lambda entry:
            (entry[2], -abs(entry[1]), -abs(entry[0])))
        state.advance(following)
        actions.append(action)
        if progress_every and state.frame % progress_every == 0:
            print(json.dumps(dict(frame=state.frame, pair=fast_pair(state),
                elapsed_seconds=round(time.monotonic()-start, 2))), flush=True)
        if max_seconds is not None and time.monotonic()-start >= max_seconds:
            break
    certificate = dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=state.frame, q0='501/500', initial_pair=['-1','0'],
        actions=actions, final_pair_hex=state.endpoint(),
        source_certificate='exact endpoint continuation',
        tail_policy='exact one-step maximum angular margin')
    return certificate, dict(reached_target=state.frame==target_frame,
        dead_end=dead_end, elapsed_seconds=round(time.monotonic()-start,2),
        pair=fast_pair(state))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--target-frame',type=int,required=True)
    parser.add_argument('--progress-every',type=int,default=10000)
    parser.add_argument('--max-seconds',type=float)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=json.loads(args.source.read_text(encoding='utf-8'))
    certificate,result=continue_prefix(source,args.target_frame,
        args.progress_every,args.max_seconds)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    result.update(horizon=certificate['horizon'],output=str(args.output))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
