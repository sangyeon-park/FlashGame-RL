"""Receding MPFR proposals, certified with exact integer enclosures.

Only actions whose full enclosure is safe are committed. The affine product
tree constructs the exact endpoint after the search. A failed beam says
nothing about other action sequences or universal extinction.
"""

import argparse
import json
from math import ceil, log10
import time
from pathlib import Path

from certified_fast_tail import (checked_source, exact_state, exact_endpoint,
    initial_intervals, interval_step, precision_bits)
from exact_integer_walk import State
from search_exact_collapse_continuation import beam_propose_mpfr


def extend(source, target_frame, lookahead=120, commit=80, width=32,
           precision=180, policy='stable', max_seconds=None,
           progress_every=5000, diversity_step=None, adaptive=False,
           preserve_lookahead=False):
    if (target_frame < source['horizon'] or not 0 < commit <= lookahead or
            width < 1 or precision < 50):
        raise ValueError('invalid search settings')
    base = exact_state(source)
    fallback_precision = max(precision, 300)
    if adaptive:
        amplification = 3+(500+target_frame+max(lookahead, 200))/150000
        fallback_precision = max(fallback_precision,
            ceil(max(lookahead, 200)*log10(amplification))+70)
    # Preserve more source precision than each numerical beam uses, including
    # at the final committed step. The intervals remain the authoritative check.
    extra_outlook = max(lookahead, 200 if adaptive else lookahead) if preserve_lookahead else 0
    bits = precision_bits(target_frame+extra_outlook,
                          target_frame-base.frame+extra_outlook)
    bits += int((fallback_precision if adaptive else precision)*3.322)+128
    previous, current, scale = initial_intervals(base, bits)
    if (previous[0] < -110*scale or previous[1] > 80*scale or
            current[0] < -110*scale or current[1] > 80*scale):
        raise ValueError('base enclosure not safe')
    actions, turns = [], []
    frame = base.frame
    started = time.monotonic()
    last_report = frame
    failure = None
    wide_until = base.frame
    fallback_events = []
    while frame < target_frame:
        wide = adaptive and frame < wide_until
        active_lookahead = max(lookahead, 200) if wide else lookahead
        active_commit = max(commit, 100) if wide else commit
        active_width = max(width, 256) if wide else width
        active_precision = fallback_precision if wide else precision
        horizon = (active_lookahead if preserve_lookahead else
                   min(active_lookahead, target_frame-frame))
        length = min(active_commit, target_frame-frame)
        # The midpoint is only a proposal origin. Its use never replaces the
        # enclosure checks against the original verified exact endpoint.
        approximate = State(frame, (previous[0]+previous[1])//2,
                             (current[0]+current[1])//2, scale)
        ranked = beam_propose_mpfr(approximate, [[]], horizon, active_precision,
            policy, active_width, diversity_step=diversity_step)
        accepted = None
        for proposed_length, _, proposal in ranked:
            required_length = horizon if preserve_lookahead else length
            if proposed_length < required_length:
                continue
            p, c = previous, current
            proposed_turns = []
            checked_length = horizon if preserve_lookahead else length
            committed_pair = None
            for offset, action in enumerate(proposal[:checked_length], 1):
                result = interval_step(p, c, scale, frame+offset, action)
                if result is None:
                    break
                following, wrap, _ = result
                proposed_turns.append(wrap)
                p, c = c, following
                if offset == length:
                    committed_pair = p, c
            else:
                accepted = (proposal[:length], proposed_turns[:length],
                            committed_pair[0], committed_pair[1])
                break
        if accepted is None:
            if adaptive and not wide and (width < 256 or lookahead < 200 or
                                          precision < 300):
                wide_until = frame+5000
                fallback_events.append(dict(frame=frame,
                    maximum_proposed_length=ranked[0][0] if ranked else 0))
                print(json.dumps(dict(frame=frame, event='widen_proposal_search',
                    width=max(width, 256), lookahead=max(lookahead, 200),
                    precision=fallback_precision)), flush=True)
                continue
            failure = dict(frame=frame+1, reason='no_certified_beam_lookahead',
                maximum_proposed_length=ranked[0][0] if ranked else 0,
                universal_extinction_proven=False)
            break
        proposal, proposed_turns, previous, current = accepted
        actions.extend(proposal)
        turns.extend(proposed_turns)
        frame += length
        if progress_every and frame-last_report >= progress_every:
            print(json.dumps(dict(frame=frame,
                elapsed_seconds=round(time.monotonic()-started, 2))), flush=True)
            last_report = frame
        if max_seconds is not None and time.monotonic()-started >= max_seconds:
            break
    endpoint = exact_endpoint(base, actions, turns)
    certificate = dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=frame, q0='501/500', initial_pair=['-1', '0'],
        actions=source['actions']+actions, final_pair_hex=endpoint,
        source_certificate='verified base plus integer interval certified beam',
        tail_policy=f'lookahead {lookahead}, commit {commit}, width {width}, '
                    f'precision {precision}, policy {policy}, adaptive {adaptive}, '
                    f'preserve lookahead {preserve_lookahead}')
    return certificate, dict(horizon=frame, reached_target=frame==target_frame,
        added_actions=len(actions), failure=failure, enclosure_bits=bits,
        fallback_events=fallback_events,
        full_proposal_outlook_exactly_checked=preserve_lookahead,
        finite_survival_proven_given_verified_base=True,
        infinite_survival_proven=False,
        elapsed_seconds=round(time.monotonic()-started, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--base-sha256', required=True)
    parser.add_argument('--target-frame', type=int, required=True)
    parser.add_argument('--lookahead', type=int, default=120)
    parser.add_argument('--commit', type=int, default=80)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--precision', type=int, default=180)
    parser.add_argument('--policy', choices=('margin', 'stable'), default='stable')
    parser.add_argument('--diversity-step', type=float)
    parser.add_argument('--adaptive', action='store_true',
        help='retry a failed narrow proposal search with width 256 for 5000 steps')
    parser.add_argument('--preserve-lookahead', action='store_true',
        help='require the complete numerical lookahead even near the target frame')
    parser.add_argument('--max-seconds', type=float)
    parser.add_argument('--progress-every', type=int, default=5000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = checked_source(args.source, args.base_sha256)
    certificate, report = extend(source, args.target_frame, args.lookahead,
        args.commit, args.width, args.precision, args.policy, args.max_seconds,
        args.progress_every, args.diversity_step, args.adaptive,
        args.preserve_lookahead)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(certificate, indent=2), encoding='utf-8')
    report['output'] = str(args.output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
