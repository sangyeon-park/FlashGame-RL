"""Replay true-start angle dynamics using one shared, unreduced denominator.

This is an exact finite-prefix search tool.  Its output does not establish
survival beyond the last checked frame.
"""

import argparse
import json
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from audit_exact_action_prefix import fraction_hex

try:
    import gmpy2
except ImportError:
    gmpy2 = None


D = 150000


@dataclass
class State:
    frame: int = 0
    previous: int = -1
    current: int = 0
    denominator: int = 1

    def next_for_action(self, action):
        """Compute one exact transition; return None when the angle is unsafe."""
        frame = self.frame + 1
        q_numerator = 500 + frame
        denominator = D * self.denominator
        base = ((2 * D + q_numerator) * self.current
                - D * self.previous)
        impulse = 300 * q_numerator * self.denominator
        wrap_denominator = 360 * denominator
        raw = base + action * impulse
        turns = (raw + 180 * denominator) // wrap_denominator
        following = raw - turns * wrap_denominator
        if not -110 * denominator <= following <= 80 * denominator:
            return None
        margin = min(following + 110 * denominator,
                     80 * denominator - following)
        return (action, following, margin)

    def candidates(self):
        """Return safe (action, next numerator, margin numerator) triples."""
        Q = 501 + self.frame
        denominator = D * self.denominator
        base = ((2 * D + Q) * self.current - D * self.previous)
        wrap_denominator = 360 * denominator
        lower, upper = -110 * denominator, 80 * denominator
        half = 180 * denominator
        if Q <= 1000000:
            # Safe input angles bound the raw base to a few turns here.
            # Comparisons avoid division of two very large exact integers.
            while base >= half:
                base -= wrap_denominator
            while base < -half:
                base += wrap_denominator
        else:
            base -= ((base + half) // wrap_denominator) * wrap_denominator
        residue = Q % 180000
        impulse = 300 * residue * self.denominator
        if residue >= 90000:
            impulse -= wrap_denominator
        choices = []
        for action in (-1, 0, 1):
            following = base + action * impulse
            if following >= half:
                following -= wrap_denominator
            elif following < -half:
                following += wrap_denominator
            if lower <= following <= upper:
                margin = min(following-lower, upper-following)
                choices.append((action, following, margin))
        return choices

    def advance(self, following):
        self.previous, self.current = D * self.current, following
        self.denominator *= D
        self.frame += 1

    def rewind(self, action):
        """Undo a safe transition; the earlier angle is unique in [-110,80]."""
        if self.frame < 1 or action not in (-1, 0, 1):
            raise ValueError('invalid reverse step')
        Q = 500 + self.frame
        denominator = D * self.denominator
        raw = ((2 * D + Q) * self.previous
               + action * 300 * Q * self.denominator
               - D * self.current)
        earlier = raw - 360 * denominator * ((raw + 180 * denominator) //
                                              (360 * denominator))
        if not -110 * denominator <= earlier <= 80 * denominator:
            raise ValueError('reversed earlier angle is unsafe')
        self.previous, self.current = earlier, D * self.previous
        self.denominator = denominator
        self.frame -= 1

    def endpoint(self):
        if gmpy2 is not None:
            denominator = gmpy2.mpz(self.denominator)

            def encode(numerator):
                numerator = gmpy2.mpz(numerator)
                common = gmpy2.gcd(numerator, denominator)
                reduced = numerator // common
                return dict(
                    numerator=('-' if reduced < 0 else '') +
                              gmpy2.digits(abs(reduced), 16),
                    denominator=gmpy2.digits(denominator // common, 16))

            return [encode(self.previous), encode(self.current)]
        return [fraction_hex(Fraction(self.previous, self.denominator)),
                fraction_hex(Fraction(self.current, self.denominator))]

    def approx_pair(self):
        return [float(Fraction(self.previous, self.denominator)),
                float(Fraction(self.current, self.denominator))]


def walk(source, target_frames, progress_every=0, max_seconds=None):
    """Follow a certified prefix, then choose the best immediate margin."""
    if source.get('kind') != 'exact_true_start_action_prefix_v1' or (
            source.get('initial_pair') != ['-1', '0'] or
            source.get('q0') != '501/500'):
        raise ValueError('wrong source certificate')
    if len(source['actions']) != source['horizon'] or not all(
            type(a) is int and a in (-1, 0, 1) for a in source['actions']):
        raise ValueError('invalid source actions')
    if target_frames < source['horizon']:
        raise ValueError('target is before source prefix')
    state = State()
    actions = []
    start = time.monotonic()
    dead_end = False
    for frame in range(1, target_frames + 1):
        if frame <= source['horizon']:
            action = source['actions'][frame - 1]
            choice = state.next_for_action(action)
            if choice is None:
                raise ValueError(f'source action unsafe at frame {frame}')
            _, following, _ = choice
        else:
            choices = state.candidates()
            if not choices:
                dead_end = True
                break
            action, following, _ = max(
                choices, key=lambda entry:
                (entry[2], -abs(entry[1]), -abs(entry[0])))
        state.advance(following)
        actions.append(action)
        if frame == source['horizon'] and state.endpoint() != source['final_pair_hex']:
            raise ValueError('integer replay differs from certified endpoint')
        if progress_every and frame % progress_every == 0:
            print(json.dumps(dict(frame=frame, pair=state.approx_pair(),
                                  elapsed_seconds=round(time.monotonic()-start, 2))),
                  flush=True)
        if max_seconds is not None and time.monotonic()-start >= max_seconds:
            break
    certificate = dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=state.frame, q0='501/500', initial_pair=['-1','0'],
        actions=actions, final_pair_hex=state.endpoint(),
        source_certificate='integer replay of certified prefix',
        tail_policy='exact one-step maximum angular margin')
    return certificate, dict(reached_target=state.frame == target_frames,
        dead_end=dead_end, elapsed_seconds=round(time.monotonic()-start, 2),
        pair=state.approx_pair())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--target-frames', type=int, required=True)
    parser.add_argument('--progress-every', type=int, default=0)
    parser.add_argument('--max-seconds', type=float)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding='utf-8'))
    certificate, result = walk(source, args.target_frames,
                               args.progress_every, args.max_seconds)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(certificate, indent=2), encoding='utf-8')
        result['output'] = str(args.output)
    result['horizon'] = certificate['horizon']
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
