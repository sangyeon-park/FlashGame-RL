"""Branch from a certified true-start prefix and extend it in exact physics.

The greedy tail maximizes immediate angular margin.  It provides finite
reachable witnesses; no finite extension is an infinite-survival proof.
"""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from analyze_infinite_survival import angle_pair_transition
from audit_exact_action_prefix import fraction_hex,verify_exact_action_prefix


def build(source, branch_frame, branch_action, target_frames):
    if not 1<=branch_frame<=source['horizon'] or branch_action not in (-1,0,1):
        raise ValueError('invalid branch')
    if target_frames<branch_frame:raise ValueError('target before branch')
    if not verify_exact_action_prefix(source)['ok']:
        raise ValueError('source prefix is not certified')
    actions=list(source['actions'][:branch_frame-1])
    previous,current=F(-1),F(0)
    for index,action in enumerate(actions):
        following=angle_pair_transition(previous,current,F(501+index,500),action)
        previous,current=current,following
    q=F(500+branch_frame,500)
    following=angle_pair_transition(previous,current,q,branch_action)
    if not -110<=following<=80:raise ValueError('branch action is unsafe')
    actions.append(branch_action);previous,current=current,following
    for frame in range(branch_frame+1,target_frames+1):
        q=F(500+frame,500)
        options=[]
        for action in (-1,0,1):
            following=angle_pair_transition(previous,current,q,action)
            if -110<=following<=80:
                margin=min(following+110,80-following)
                options.append((margin,-abs(following),-abs(action),action,following))
        if not options:break
        *_,action,following=max(options)
        actions.append(action);previous,current=current,following
    return dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=len(actions),q0='501/500',initial_pair=['-1','0'],
        actions=actions,final_pair_hex=[fraction_hex(previous),fraction_hex(current)],
        source_certificate=source.get('source_log'),
        branch_frame=branch_frame,branch_action=branch_action,
        tail_policy='exact one-step maximum angular margin')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--branch-frame',type=int,required=True)
    parser.add_argument('--branch-action',type=int,choices=(-1,0,1),required=True)
    parser.add_argument('--target-frames',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=json.loads(args.source.read_text(encoding='utf-8'))
    certificate=build(source,args.branch_frame,args.branch_action,args.target_frames)
    verdict=verify_exact_action_prefix(certificate)
    if not verdict['ok']:raise RuntimeError(verdict)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    print(json.dumps(dict(verification=verdict,
        reached_target=certificate['horizon']==args.target_frames,
        output=str(args.output)),indent=2))


if __name__=='__main__':main()
