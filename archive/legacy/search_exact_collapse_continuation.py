"""Rank collapse-window suffixes numerically, then certify a continuation exactly.

The Decimal search is only a proposal mechanism.  The emitted action prefix is
replayed from an exact source endpoint before it is saved.
"""

import argparse
import json
from dataclasses import dataclass
from decimal import Decimal as Dec, ROUND_FLOOR, localcontext
from pathlib import Path

from plan_exact_chunks import approximate_pair, check_chunk, state_from_certificate
from exact_integer_walk import State

try:
    import gmpy2
except ImportError:
    gmpy2 = None


@dataclass
class BeamNode:
    previous: Dec
    current: Dec
    actions: tuple
    score: Dec


def successor(previous, current, frame, action):
    q = Dec(500 + frame) / Dec(500)
    raw = (Dec(2) + q / Dec(300)) * current - previous + action * q
    turns = ((raw + 180) / 360).to_integral_value(rounding=ROUND_FLOOR)
    following = raw - 360 * turns
    if not -110 <= following <= 80:
        return None
    return current, following


def propose(source, suffixes, tail, precision, policy):
    state = state_from_certificate(source)
    with localcontext() as context:
        context.prec = precision
        origin = approximate_pair(state, int((precision + 15) * 3.322))
        ranked = []
        for suffix in suffixes:
            previous, current = origin
            actions = []
            for action in suffix:
                result = successor(previous, current, state.frame + len(actions) + 1,
                                   action)
                if result is None:
                    break
                previous, current = result
                actions.append(action)
            else:
                for _ in range(tail):
                    frame = state.frame + len(actions) + 1
                    candidates = []
                    for action in (-1, 0, 1):
                        result = successor(previous, current, frame, action)
                        if result is None:
                            continue
                        next_previous, next_current = result
                        if policy == 'stable':
                            q = Dec(500 + frame) / Dec(500)
                            c = q / 300
                            h = (c + (c * c + 4 * c).sqrt()) / 2
                            phase = (1 + h) * next_current - next_previous
                            phase -= 360 * ((phase + 180) / 360).to_integral_value(
                                rounding=ROUND_FLOOR)
                            score = -abs(phase)
                        else:
                            score = min(next_current + 110, 80 - next_current)
                        candidates.append((score, -abs(action), action, result))
                    if not candidates:
                        break
                    _, _, action, (previous, current) = max(candidates)
                    actions.append(action)
            ranked.append((len(actions),
                           min(current + 110, 80 - current),
                           tuple(actions)))
        ranked.sort(reverse=True)
        return ranked


def beam_propose(source, suffixes, tail, precision, policy, width, progress=False):
    state = source if isinstance(source, State) else state_from_certificate(source)
    with localcontext() as context:
        context.prec = precision
        origin = approximate_pair(state, int((precision + 15) * 3.322))
        beam = []
        for suffix in suffixes:
            previous, current = origin
            for offset, action in enumerate(suffix, 1):
                result = successor(previous, current, state.frame + offset, action)
                if result is None:
                    break
                previous, current = result
            else:
                if policy == 'stable':
                    frame = state.frame + len(suffix)
                    q = Dec(500 + frame) / Dec(500)
                    c = q / 300
                    h = (c + (c*c + 4*c).sqrt()) / 2
                    phase = (1 + h) * current - previous
                    phase -= 360 * ((phase + 180) / 360).to_integral_value(
                        rounding=ROUND_FLOOR)
                    score = -abs(phase)
                else:
                    score = min(current + 110, 80 - current)
                beam.append(BeamNode(previous, current, tuple(suffix), score))
        if not beam:
            return []

        def select(nodes):
            nodes.sort(key=lambda node: node.score, reverse=True)
            selected = []
            bins = set()
            for node in nodes:
                cell = (int((node.previous * 1000000).to_integral_value(
                            rounding=ROUND_FLOOR)),
                        int((node.current * 1000000).to_integral_value(
                            rounding=ROUND_FLOOR)))
                if cell not in bins:
                    bins.add(cell)
                    selected.append(node)
                    if len(selected) >= max(1, width // 2):
                        break
            selected_ids = {id(node) for node in selected}
            for node in nodes:
                if len(selected) >= width:
                    break
                if id(node) not in selected_ids:
                    selected.append(node)
            return selected

        beam = select(beam)
        if progress:
            print(json.dumps(dict(frame=state.frame + len(beam[0].actions),
                                  retained=len(beam))), flush=True)
        for _ in range(tail):
            frame = state.frame + len(beam[0].actions) + 1
            expanded = []
            q = Dec(500 + frame) / Dec(500)
            c = q / 300
            h = (c + (c*c + 4*c).sqrt()) / 2 if policy == 'stable' else None
            for node in beam:
                for action in (-1, 0, 1):
                    result = successor(node.previous, node.current, frame, action)
                    if result is None:
                        continue
                    previous, current = result
                    if policy == 'stable':
                        phase = (1 + h) * current - previous
                        phase -= 360 * ((phase + 180) / 360).to_integral_value(
                            rounding=ROUND_FLOOR)
                        score = -abs(phase)
                    else:
                        score = min(current + 110, 80 - current)
                    expanded.append(BeamNode(previous, current,
                                             node.actions + (action,), score))
            if not expanded:
                break
            beam = select(expanded)
            if progress and (frame % 10 == 0 or len(beam) < 10):
                print(json.dumps(dict(frame=frame, expanded=len(expanded),
                                      retained=len(beam))), flush=True)
        return [(len(node.actions), node.score, node.actions)
                for node in sorted(beam, key=lambda node: node.score, reverse=True)]


def beam_propose_mpfr(source, suffixes, tail, precision, policy, width,
                      progress=False, return_nodes=False,
                      diversity_step=None):
    """GMP-backed proposal search; exact replay is still required afterward."""
    if gmpy2 is None:
        raise RuntimeError('gmpy2 is needed for the MPFR proposal backend')
    state = source if isinstance(source, State) else state_from_certificate(source)
    bits = int(precision * 3.322) + 100
    with gmpy2.context(precision=bits):
        origin = (gmpy2.mpfr(state.previous) / gmpy2.mpfr(state.denominator),
                  gmpy2.mpfr(state.current) / gmpy2.mpfr(state.denominator))
        beam = []
        stable_multipliers = {}

        def score_state(previous, current, frame):
            if policy == 'margin':
                return min(current + 110, 80 - current)
            if frame not in stable_multipliers:
                q = gmpy2.mpfr(500 + frame) / 500
                c = q / 300
                h = (c + gmpy2.sqrt(c*c + 4*c)) / 2
                stable_multipliers[frame] = 1 + h
            phase = stable_multipliers[frame] * current - previous
            phase -= 360 * gmpy2.floor((phase + 180) / 360)
            return -abs(phase)

        def step(previous, current, frame, action):
            q = gmpy2.mpfr(500 + frame) / 500
            raw = (2 + q / 300) * current - previous + action * q
            following = raw - 360 * gmpy2.floor((raw + 180) / 360)
            if not -110 <= following <= 80:
                return None
            return current, following

        def select(nodes):
            nodes.sort(key=lambda node: node.score, reverse=True)
            selected, bins = [], set()
            for node in nodes:
                if diversity_step is None:
                    cell = (int(gmpy2.floor(node.previous * 1000000)),
                            int(gmpy2.floor(node.current * 1000000)))
                else:
                    cell = (int(gmpy2.floor(node.previous / diversity_step)),
                            int(gmpy2.floor(node.current / diversity_step)))
                if cell not in bins:
                    bins.add(cell)
                    selected.append(node)
                    if len(selected) >= max(1, width // 2):
                        break
            selected_ids = {id(node) for node in selected}
            for node in nodes:
                if len(selected) >= width:
                    break
                if id(node) not in selected_ids:
                    selected.append(node)
            return selected

        for suffix in suffixes:
            previous, current = origin
            for offset, action in enumerate(suffix, 1):
                result = step(previous, current, state.frame + offset, action)
                if result is None:
                    break
                previous, current = result
            else:
                beam.append(BeamNode(previous, current, tuple(suffix),
                    score_state(previous, current, state.frame + len(suffix))))
        if not beam:
            return []
        beam = select(beam)
        if progress:
            print(json.dumps(dict(frame=state.frame + len(beam[0].actions),
                                  retained=len(beam))), flush=True)
        for _ in range(tail):
            frame = state.frame + len(beam[0].actions) + 1
            expanded = []
            q = gmpy2.mpfr(500 + frame) / 500
            coefficient = 2 + q / 300
            for node in beam:
                base = coefficient * node.current - node.previous
                for action in (-1, 0, 1):
                    raw = base + action * q
                    current = raw - 360 * gmpy2.floor((raw + 180) / 360)
                    if not -110 <= current <= 80:
                        continue
                    previous = node.current
                    expanded.append(BeamNode(previous, current,
                        node.actions + (action,),
                        score_state(previous, current, frame)))
            if not expanded:
                break
            beam = select(expanded)
            if progress and (frame % 10 == 0 or len(beam) < 10):
                print(json.dumps(dict(frame=frame, expanded=len(expanded),
                                      retained=len(beam))), flush=True)
        ordered = sorted(beam, key=lambda node: node.score, reverse=True)
        if return_nodes:
            return ordered
        return [(len(node.actions), node.score, node.actions)
                for node in ordered]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('suffix_set', nargs='?', type=Path)
    parser.add_argument('--tail', type=int, default=100)
    parser.add_argument('--precision', type=int, default=220)
    parser.add_argument('--policy', choices=('margin', 'stable'), default='margin')
    parser.add_argument('--beam-width', type=int, default=0)
    parser.add_argument('--mpfr', action='store_true')
    parser.add_argument('--diversity-step', type=int,
                        help='keep one MPFR beam state per coarse angle cell')
    parser.add_argument('--progress', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding='utf-8'))
    suffix_set = (json.loads(args.suffix_set.read_text(encoding='utf-8'))
                  if args.suffix_set else
                  dict(entry_frame=source['horizon'], suffixes=[[]]))
    if suffix_set['entry_frame'] != source['horizon']:
        raise ValueError('suffix entry frame differs from source endpoint')
    if args.beam_width:
        beam_search = beam_propose_mpfr if args.mpfr else beam_propose
        extra = ({'diversity_step':args.diversity_step}
                 if args.mpfr else {})
        if args.diversity_step is not None and not args.mpfr:
            parser.error('--diversity-step requires --mpfr')
        ranked = beam_search(source, suffix_set['suffixes'], args.tail,
                             args.precision, args.policy, args.beam_width,
                             args.progress,**extra)
    else:
        ranked = propose(source, suffix_set['suffixes'], args.tail,
                         args.precision, args.policy)
    state = state_from_certificate(source)
    accepted = None
    for length, margin, proposal in ranked:
        exact = check_chunk(state, proposal)
        if exact is not None:
            accepted = length, margin, proposal, exact
            break
    if accepted is None:
        raise RuntimeError('no numerically proposed continuation checked exactly')
    length, margin, proposal, exact = accepted
    certificate = dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=exact.frame, q0='501/500', initial_pair=['-1', '0'],
        actions=source['actions'] + list(proposal),
        final_pair_hex=exact.endpoint(),
        source_certificate='exact collapse entry plus checked numeric suffix',
        tail_policy=f'all safe collapse suffixes plus {args.policy} greedy tail')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(certificate, indent=2), encoding='utf-8')
    print(json.dumps(dict(horizon=exact.frame, added=length,
                          proposed_max_length=ranked[0][0],
                          numeric_final_margin=str(margin),
                          output=str(args.output)), indent=2))


if __name__ == '__main__':
    main()
