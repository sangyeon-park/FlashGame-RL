"""Extend a verified exact prefix through q mod 360 in [85,275].

The circle-gap theorem guarantees at least one safe action for every safe
angle pair in this range. This script computes one such action and exact
endpoint; it can save intermediate checked prefixes for long runs.
"""

import argparse
import json
import time
from pathlib import Path

import gmpy2

from plan_exact_chunks import state_from_certificate


def extend(source, target_frame, max_seconds=None, progress_every=10000):
    if (source.get('kind') != 'exact_true_start_action_prefix_v1' or
            source.get('q0') != '501/500' or
            source.get('initial_pair') != ['-1','0'] or
            source.get('horizon') != len(source.get('actions',[])) or
            target_frame < source['horizon']):
        raise ValueError('invalid source certificate or target')
    state=state_from_certificate(source)
    state.previous=gmpy2.mpz(state.previous)
    state.current=gmpy2.mpz(state.current)
    state.denominator=gmpy2.mpz(state.denominator)
    actions=list(source['actions'])
    started=time.monotonic()
    while state.frame<target_frame:
        frame=state.frame+1
        q_numerator=500+frame
        residue=q_numerator%180000
        if not 42500<=residue<=137500:
            raise ValueError(f'frame {frame} is outside guaranteed easy phase')
        choices=state.candidates()
        if not choices:
            raise AssertionError('circle-gap theorem contradicted')
        action,following,_=max(
            choices,key=lambda item:(item[2],-abs(item[1]),-abs(item[0])))
        state.advance(following)
        actions.append(action)
        if progress_every and state.frame%progress_every==0:
            print(json.dumps(dict(frame=state.frame,
                elapsed_seconds=round(time.monotonic()-started,1))),flush=True)
        if (max_seconds is not None and state.frame%100==0 and
                time.monotonic()-started>=max_seconds):
            break
    certificate=dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=state.frame,q0='501/500',initial_pair=['-1','0'],
        actions=actions,final_pair_hex=state.endpoint(),
        source_certificate='exact endpoint plus guaranteed easy-phase actions',
        tail_policy='maximum exact next-angle margin in q mod 360 [85,275]')
    return certificate,dict(horizon=state.frame,
        reached_target=state.frame==target_frame,
        added_actions=state.frame-source['horizon'],
        elapsed_seconds=round(time.monotonic()-started,1))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--target-frame',type=int,required=True)
    parser.add_argument('--max-seconds',type=float)
    parser.add_argument('--progress-every',type=int,default=10000)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=json.loads(args.source.read_text(encoding='utf-8'))
    certificate,report=extend(source,args.target_frame,args.max_seconds,
                              args.progress_every)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    report['output']=str(args.output)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
