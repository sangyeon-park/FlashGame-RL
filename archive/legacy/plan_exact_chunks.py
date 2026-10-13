"""Decimal beam planning with exact integer replay after every short chunk.

The decimal beam is only a proposal mechanism.  Each committed action is
checked against the exact rational state.  Saved prefixes are finite proofs.
"""

import argparse
import json
import time
from dataclasses import dataclass
from decimal import Decimal as Dec, localcontext, ROUND_FLOOR
from math import lcm
from pathlib import Path

from exact_integer_walk import State


@dataclass
class Node:
    previous: Dec
    current: Dec
    actions: tuple
    margin: Dec


def parse_hex_fraction(value):
    numerator = value['numerator']
    return int(numerator, 16), int(value['denominator'], 16)


def state_from_certificate(source):
    (pn, pd), (cn, cd) = map(parse_hex_fraction, source['final_pair_hex'])
    denominator = lcm(pd, cd)
    return State(source['horizon'], pn*(denominator//pd),
                 cn*(denominator//cd), denominator)


def approximate_pair(state, bits=560):
    shift = max(0, state.denominator.bit_length()-bits)
    denominator = Dec(state.denominator >> shift)
    return (Dec(state.previous >> shift)/denominator,
            Dec(state.current >> shift)/denominator)


def beam_chunk(state, length, width, precision, score='margin'):
    with localcontext() as ctx:
        ctx.prec = precision
        # Preserve more source bits than the decimal context can use; otherwise
        # a long beam can amplify conversion error before it reaches the end.
        previous, current = approximate_pair(state, int((precision+20)*3.322)+2)
        beam = [Node(previous, current, (), Dec(0))]
        for offset in range(1, length+1):
            frame = state.frame+offset
            q = Dec(500+frame)/Dec(500)
            coefficient = Dec(2)+q/Dec(300)
            if score == 'stable':
                c = q/Dec(300)
                h = (c+(c*c+4*c).sqrt())/2
            expanded = []
            for node in beam:
                base = coefficient*node.current-node.previous
                for action in (-1,0,1):
                    raw = base+Dec(action)*q
                    turns = ((raw+180)/360).to_integral_value(rounding=ROUND_FLOOR)
                    following = raw-360*turns
                    if -110<=following<=80:
                        margin = min(following+110,80-following)
                        if score == 'stable':
                            phase = (1+h)*following-node.current
                            phase -= 360*((phase+180)/360).to_integral_value(
                                rounding=ROUND_FLOOR)
                            priority = -abs(phase)
                        else:
                            priority = margin
                        expanded.append(Node(node.current, following,
                                             node.actions+(action,), priority))
            if not expanded:
                return []
            expanded.sort(key=lambda node: node.margin, reverse=True)
            selected=[]; bins=set()
            for node in expanded:
                cell=(int((node.previous*10).to_integral_value(rounding=ROUND_FLOOR)),
                      int((node.current*10).to_integral_value(rounding=ROUND_FLOOR)))
                if cell not in bins:
                    selected.append(node);bins.add(cell)
                    if len(selected)>=width//2:break
            selected_ids={id(node) for node in selected}
            for node in expanded:
                if len(selected)>=width:break
                if id(node) not in selected_ids:selected.append(node)
            beam=selected
        return [node.actions for node in beam]


def check_chunk(state, actions):
    s=State(state.frame,state.previous,state.current,state.denominator)
    for action in actions:
        choice=s.next_for_action(action)
        if choice is None:return None
        s.advance(choice[1])
    return s


def plan(source, target_frame, chunk_size, width, precision,
         progress_every=0, max_seconds=None, score='margin'):
    if source.get('kind')!='exact_true_start_action_prefix_v1' or (
            source.get('q0')!='501/500' or source.get('initial_pair')!=['-1','0']):
        raise ValueError('wrong source certificate')
    state=state_from_certificate(source)
    actions=list(source['actions'])
    start=time.monotonic();failure=None
    while state.frame<target_frame:
        length=min(chunk_size,target_frame-state.frame)
        proposals=beam_chunk(state,length,width,precision,score)
        accepted=None
        for proposal in proposals:
            next_state=check_chunk(state,proposal)
            if next_state is not None:
                accepted=(proposal,next_state);break
        if accepted is None:
            failure=dict(frame=state.frame+1,reason='no_exact_beam_chunk')
            break
        proposal,state=accepted
        actions.extend(proposal)
        if progress_every and (state.frame-source['horizon'])//progress_every != (
                state.frame-len(proposal)-source['horizon'])//progress_every:
            print(json.dumps(dict(frame=state.frame,pair=[float(x) for x in
                approximate_pair(state,220)],
                elapsed_seconds=round(time.monotonic()-start,2))),flush=True)
        if max_seconds is not None and time.monotonic()-start>=max_seconds:
            break
    certificate=dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=state.frame,q0='501/500',initial_pair=['-1','0'],
        actions=actions,final_pair_hex=state.endpoint(),
        source_certificate='certified exact prefix plus checked decimal proposals',
        tail_policy=f'decimal beam chunk {chunk_size} width {width} precision {precision} score {score}')
    return certificate,dict(reached_target=state.frame==target_frame,
        failure=failure,elapsed_seconds=round(time.monotonic()-start,2),
        pair=[float(x) for x in approximate_pair(state,220)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--target-frame',type=int,required=True)
    parser.add_argument('--chunk-size',type=int,default=100)
    parser.add_argument('--width',type=int,default=64)
    parser.add_argument('--precision',type=int,default=160)
    parser.add_argument('--score',choices=('margin','stable'),default='margin')
    parser.add_argument('--progress-every',type=int,default=1000)
    parser.add_argument('--max-seconds',type=float)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=json.loads(args.source.read_text(encoding='utf-8'))
    certificate,result=plan(source,args.target_frame,args.chunk_size,
                            args.width,args.precision,args.progress_every,
                            args.max_seconds,args.score)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    result.update(output=str(args.output),horizon=certificate['horizon'])
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
