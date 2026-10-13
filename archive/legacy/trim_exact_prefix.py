"""Trim a certified exact action prefix by uniquely reversing safe steps."""

import argparse
import json
from pathlib import Path

from plan_exact_chunks import state_from_certificate


def trim(source, target_frame):
    if not 0 <= target_frame <= source['horizon']:
        raise ValueError('target outside source prefix')
    state=state_from_certificate(source)
    for action in reversed(source['actions'][target_frame:]):
        state.rewind(action)
    if state.frame != target_frame:
        raise AssertionError('wrong reverse frame')
    result=dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=target_frame,q0='501/500',initial_pair=['-1','0'],
        actions=source['actions'][:target_frame],final_pair_hex=state.endpoint(),
        source_certificate='safe unique reverse of longer exact prefix')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--target-frame',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=json.loads(args.source.read_text(encoding='utf-8'))
    result=trim(source,args.target_frame)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(horizon=result['horizon'],output=str(args.output))))


if __name__=='__main__':main()
