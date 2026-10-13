"""Extend an exact prefix using a Decimal beam with uncommitted lookahead.

Only the first `commit` actions of each numerically proposed `lookahead` path
are adopted.  Every adopted action is checked by the exact integer map.
The output remains a finite survival witness, never an infinite proof.
"""

import argparse
import json
import time
from pathlib import Path

from plan_exact_chunks import check_chunk, state_from_certificate
from search_exact_collapse_continuation import beam_propose, beam_propose_mpfr

try:
    import gmpy2
except ImportError:
    gmpy2 = None


def extend(source, target_frame, lookahead, commit, width, precision,
           policy, max_seconds, progress_every, mpfr=False):
    if not 0 < commit < lookahead or width < 1 or precision < 50:
        raise ValueError('invalid beam settings')
    state = state_from_certificate(source)
    if mpfr:
        if gmpy2 is None:
            raise RuntimeError('gmpy2 is needed for the MPFR backend')
        state.previous = gmpy2.mpz(state.previous)
        state.current = gmpy2.mpz(state.current)
        state.denominator = gmpy2.mpz(state.denominator)
    actions = list(source['actions'])
    started = time.monotonic()
    failure = None
    last_report = state.frame
    while state.frame < target_frame:
        horizon = min(lookahead, target_frame - state.frame)
        length = min(commit, target_frame - state.frame)
        search = beam_propose_mpfr if mpfr else beam_propose
        ranked = search(state, [[]], horizon, precision,
                        policy, width)
        accepted = None
        for proposed_length, _, proposal in ranked:
            if proposed_length < length:
                continue
            exact = check_chunk(state, proposal[:length])
            if exact is not None:
                accepted = proposal[:length], exact
                break
        if accepted is None:
            failure = dict(frame=state.frame + 1,
                           reason='no_exact_beam_lookahead',
                           maximum_proposed_length=ranked[0][0] if ranked else 0)
            break
        proposal, state = accepted
        actions.extend(proposal)
        if progress_every and state.frame - last_report >= progress_every:
            print(json.dumps(dict(frame=state.frame,
                                  elapsed_seconds=round(time.monotonic()-started, 1))),
                  flush=True)
            last_report = state.frame
        if max_seconds is not None and time.monotonic()-started >= max_seconds:
            break
    certificate = dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=state.frame, q0='501/500', initial_pair=['-1','0'],
        actions=actions, final_pair_hex=state.endpoint(),
        source_certificate='exact prefix plus checked receding Decimal beam',
        tail_policy=(f'lookahead {lookahead}, commit {commit}, width {width}, '
                     f'precision {precision}, score {policy}'))
    return certificate, dict(reached_target=state.frame==target_frame,
        failure=failure, elapsed_seconds=round(time.monotonic()-started,1),
        horizon=state.frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--target-frame', type=int, required=True)
    parser.add_argument('--lookahead', type=int, default=300)
    parser.add_argument('--commit', type=int, default=150)
    parser.add_argument('--width', type=int, default=2000)
    parser.add_argument('--precision', type=int, default=350)
    parser.add_argument('--policy', choices=('margin','stable'), default='margin')
    parser.add_argument('--mpfr', action='store_true')
    parser.add_argument('--max-seconds', type=float)
    parser.add_argument('--progress-every', type=int, default=1000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding='utf-8'))
    certificate, report = extend(source, args.target_frame, args.lookahead,
                                 args.commit, args.width, args.precision,
                                 args.policy, args.max_seconds,
                                 args.progress_every, args.mpfr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(certificate, indent=2), encoding='utf-8')
    report['output'] = str(args.output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
