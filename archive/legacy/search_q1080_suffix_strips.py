"""Search all four q=1080 target strips from a certified nearby prefix.

MPFR chooses candidates. Every saved result is checked by exact integer
transitions, then can be independently replayed by verify_q1080_intersection.py.
No absence claim is made for strips without a found candidate.
"""

import argparse
import json
from pathlib import Path

import gmpy2

from plan_exact_chunks import check_chunk, state_from_certificate
from search_exact_collapse_continuation import beam_propose_mpfr
from verify_q1080_intersection import classify_center_endpoint


def numeric_turn(node):
    if len(node.actions) == 0:
        return None
    with gmpy2.context(precision=node.previous.precision):
        y,z = node.previous,node.current
        raw_inverse = gmpy2.mpfr(28)*y/5+1080*node.actions[-1]-z
        x = raw_inverse-360*gmpy2.floor((raw_inverse+180)/360)
        raw = gmpy2.mpfr(28)*y/5-x
        for turn in (-2,-1,0,1):
            if -110+360*turn <= raw <= 80+360*turn:
                return turn
    return None


def search(source, output_dir, *, width=5000, precision=240,
           policy='margin', diversity_step=None):
    if (source.get('kind') != 'exact_true_start_action_prefix_v1' or
            source.get('q0') != '501/500' or
            source.get('initial_pair') != ['-1','0']):
        raise ValueError('wrong source certificate')
    state = state_from_certificate(source)
    tail = 539500-state.frame
    if not 1 <= tail <= 500:
        raise ValueError('source must be within 500 frames of the center')
    nodes = beam_propose_mpfr(state,[[]],tail,precision,policy,width,
                              return_nodes=True,
                              diversity_step=diversity_step)
    results = {}
    counts = {turn:0 for turn in (-2,-1,0,1)}
    for node in nodes:
        if len(node.actions) != tail:
            continue
        turn = numeric_turn(node)
        if turn is None:
            continue
        counts[turn] += 1
        if turn in results:
            continue
        exact = check_chunk(state,node.actions)
        if exact is None:
            continue
        intersection = classify_center_endpoint(
            exact.previous,exact.current,exact.denominator,node.actions[-1])
        if intersection['turn'] != turn:
            continue
        certificate = dict(kind='exact_true_start_action_prefix_v1',
            scope='finite exact-rational survival from original start',
            horizon=exact.frame,q0='501/500',initial_pair=['-1','0'],
            actions=source['actions']+list(node.actions),
            final_pair_hex=exact.endpoint(),
            source_certificate='certified prefix plus exact checked MPFR beam',
            tail_policy=f'q1080 suffix beam width {width} {policy}')
        output_dir.mkdir(parents=True,exist_ok=True)
        path=output_dir/f'q1080_turn_{turn}.json'
        path.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
        results[turn]=str(path)
        print(json.dumps(dict(found_turn=turn,path=str(path))),flush=True)
        if len(results)==4:
            break
    return dict(source_frame=state.frame,tail=tail,width=width,
                precision=precision,policy=policy,
                diversity_step=diversity_step,numeric_candidates=counts,
                exact_witnesses=results,
                missing_turns=[turn for turn in (-2,-1,0,1)
                               if turn not in results])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--width',type=int,default=5000)
    parser.add_argument('--precision',type=int,default=240)
    parser.add_argument('--policy',choices=('margin','stable'),default='margin')
    parser.add_argument('--diversity-step',type=int)
    args=parser.parse_args()
    source=json.loads(args.source.read_text(encoding='utf-8'))
    result=search(source,args.output_dir,width=args.width,
                  precision=args.precision,policy=args.policy,
                  diversity_step=args.diversity_step)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
