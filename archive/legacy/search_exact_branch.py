"""Search a short exact branch around a greedy true-start dead end.

Beam pruning is only a heuristic.  Any returned action prefix is replayable and
can be checked independently by verify_reachability_certificate.py.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

from exact_integer_walk import State


@dataclass
class Node:
    state: State
    actions: tuple
    margin: int


def search(source, branch_frame, target_frame, width):
    if not 0 <= branch_frame <= source['horizon'] < target_frame:
        raise ValueError('invalid branch/target')
    state = State()
    for frame, action in enumerate(source['actions'][:branch_frame], 1):
        choice = state.next_for_action(action)
        if choice is None:
            raise ValueError(f'unsafe source action {frame}')
        state.advance(choice[1])
    beam = [Node(state, (), 0)]
    for frame in range(branch_frame + 1, target_frame + 1):
        expanded = []
        for node in beam:
            for action, following, margin in node.state.candidates():
                s = node.state
                successor = State(s.frame+1, 150000*s.current, following,
                                  150000*s.denominator)
                expanded.append(Node(successor, node.actions+(action,), margin))
        if not expanded:
            return None, dict(dead_frame=frame, reached_frame=frame-1)
        # Keep spatially different angle pairs as well as central endpoints.
        expanded.sort(key=lambda n: n.margin, reverse=True)
        selected, bins = [], set()
        for node in expanded:
            s = node.state
            cell = (s.previous * 10 // s.denominator,
                    s.current * 10 // s.denominator)
            if cell not in bins:
                selected.append(node)
                bins.add(cell)
                if len(selected) >= width // 2:
                    break
        selected_ids = {id(node) for node in selected}
        for node in expanded:
            if len(selected) >= width:
                break
            if id(node) not in selected_ids:
                selected.append(node)
        beam = selected
        if frame % 25 == 0:
            print(json.dumps(dict(frame=frame, expanded=len(expanded),
                                  retained=len(beam))), flush=True)
    best = max(beam, key=lambda n: n.margin)
    actions = source['actions'][:branch_frame] + list(best.actions)
    certificate = dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=target_frame, q0='501/500', initial_pair=['-1','0'],
        actions=actions, final_pair_hex=best.state.endpoint(),
        source_certificate='exact beam branch from certified prefix',
        branch_frame=branch_frame, tail_policy=f'exact beam width {width}')
    return certificate, dict(reached_frame=target_frame,
                             pair=best.state.approx_pair())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--branch-frame', type=int, required=True)
    parser.add_argument('--target-frame', type=int, required=True)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding='utf-8'))
    started=time.monotonic()
    certificate,result=search(source,args.branch_frame,args.target_frame,args.width)
    if certificate:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
        result['output']=str(args.output)
    result['elapsed_seconds']=round(time.monotonic()-started,2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
