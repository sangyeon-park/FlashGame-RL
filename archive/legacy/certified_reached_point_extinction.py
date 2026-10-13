"""Exhaust all short action words from one pinned, reached exact endpoint.

This certifies only that single endpoint. It never excludes other states
reachable at the same frame from other true-start action prefixes.
"""

import argparse
import json
from pathlib import Path

from certified_fast_tail import checked_source, exact_state
from exact_integer_walk import State


def enumerate_frontiers(source, horizon, optimized=True):
    root = exact_state(source)
    if not (-110*root.denominator <= root.previous <= 80*root.denominator and
            -110*root.denominator <= root.current <= 80*root.denominator):
        raise ValueError('unsafe base endpoint')
    frontier = [root]
    counts = [1]
    for _ in range(horizon):
        following = []
        for state in frontier:
            if optimized:
                choices = state.candidates()
            else:
                choices = [choice for action in (-1, 0, 1)
                           if (choice := state.next_for_action(action)) is not None]
            for _, next_numerator, _ in choices:
                following.append(State(state.frame+1, 150000*state.current,
                    next_numerator, 150000*state.denominator))
        frontier = following
        counts.append(len(frontier))
        if not frontier:
            break
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--horizon', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.horizon <= 4:
        parser.error('--horizon must be between 1 and 4')
    source = checked_source(args.source, args.source_sha256)
    counts = enumerate_frontiers(source, args.horizon)
    independent = enumerate_frontiers(source, args.horizon, optimized=False)
    if counts != independent:
        raise ValueError('optimized and full-action enumeration disagree')
    extinct = counts[-1] == 0
    certificate = dict(kind='exact_single_reached_point_tail_v1',
        source_path=str(args.source.resolve()),
        source_sha256=args.source_sha256.lower(), source_frame=source['horizon'],
        requested_tail_length=args.horizon, safe_action_word_counts=counts,
        independent_full_impulse_enumeration_agrees=True,
        all_safe_action_words_from_this_endpoint_exhausted=True,
        no_surviving_tail_from_this_endpoint=extinct,
        this_endpoint_forced_loss_frame=(source['horizon']+len(counts)-1
                                        if extinct else None),
        original_start_universal_extinction_proven=False,
        conditional_on_previously_verified_source=True,
        scope='all short future action words from this single reached endpoint')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(certificate, indent=2), encoding='utf-8')
    print(json.dumps(certificate, indent=2))


if __name__ == '__main__':
    main()
