"""Certify finite action tails with integer intervals and a product tree.

The base endpoint is exact and must already have been verified. Every new
angle is enclosed using outward-rounded integers with denominator 2**bits.
An accepted action has one unambiguous wrap and its entire enclosure inside
[-110,80]. A balanced product of the recorded rational affine transitions
then computes the exact endpoint, without replaying huge integers per step.
This proves only the finite tail, conditional on the pinned verified base.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import gmpy2

from exact_integer_walk import State


D = 150000


def checked_source(path, expected_hash):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash.lower():
        raise ValueError('verified base hash mismatch')
    source = json.loads(raw)
    check_metadata(source)
    return source


def check_metadata(source):
    actions = source.get('actions')
    if (source.get('kind') != 'exact_true_start_action_prefix_v1' or
            source.get('q0') != '501/500' or
            source.get('initial_pair') != ['-1', '0'] or
            not isinstance(actions, list) or
            source.get('horizon') != len(actions) or
            any(type(a) is not int or a not in (-1, 0, 1) for a in actions)):
        raise ValueError('invalid certificate metadata')


def exact_state(source):
    pairs = source['final_pair_hex']
    pn, pd = (gmpy2.mpz(pairs[0][key], 16)
              for key in ('numerator', 'denominator'))
    cn, cd = (gmpy2.mpz(pairs[1][key], 16)
              for key in ('numerator', 'denominator'))
    if pd <= 0 or cd <= 0:
        raise ValueError('nonpositive denominator')
    den = gmpy2.lcm(pd, cd)
    return State(source['horizon'], pn*(den//pd), cn*(den//cd), den)


def precision_bits(target_frame, length):
    # Each enclosure width grows by at most B*max(previous widths)+2.
    # Taking 2**per_step > (3*D+500+target_frame)/D leaves 80 guard bits.
    per_step = ((3*D + 500 + target_frame)//D).bit_length()
    return max(128, length*per_step + 80)


def initial_intervals(state, bits):
    scale = gmpy2.mpz(1) << bits
    def enclose(n):
        lo, remainder = divmod(n*scale, state.denominator)
        return lo, lo + bool(remainder)
    return enclose(state.previous), enclose(state.current), scale


def interval_step(previous, current, scale, frame, action):
    qn = 500 + frame
    coefficient = 2*D + qn
    impulse = action*300*qn*scale
    raw_lo = (coefficient*current[0] - D*previous[1] + impulse)//D
    raw_hi = -((-coefficient*current[1] + D*previous[0] - impulse)//D)
    period = 360*scale
    turns = (raw_lo + 180*scale)//period
    if (raw_hi + 180*scale)//period != turns:
        return None
    lo, hi = raw_lo - turns*period, raw_hi - turns*period
    if lo < -110*scale or hi > 80*scale:
        return None
    return (lo, hi), int(turns), min(lo+110*scale, 80*scale-hi)


def compose(later, earlier):
    """Multiply matrices [[a,b,u],[c,d,v],[0,0,s]] in time order."""
    a, b, c, d, u, v, s = later
    e, f, g, h, w, x, t = earlier
    return (a*e+b*g, a*f+b*h, c*e+d*g, c*f+d*h,
            a*w+b*x+u*t, c*w+d*x+v*t, s*t)


def transition_product(first_frame, actions, turns):
    def build(start, stop):
        if stop-start == 1:
            qn = 500 + first_frame + start
            return tuple(map(gmpy2.mpz, (0, D, -D, 2*D+qn, 0,
                actions[start]*300*qn-turns[start]*360*D, D)))
        middle = (start+stop)//2
        earlier = build(start, middle)
        later = build(middle, stop)
        return compose(later, earlier)
    if not actions:
        return tuple(map(gmpy2.mpz, (1, 0, 0, 1, 0, 0, 1)))
    return build(0, len(actions))


def exact_endpoint(state, actions, turns):
    a, b, c, d, u, v, s = transition_product(state.frame+1, actions, turns)
    return State(state.frame+len(actions),
        a*state.previous+b*state.current+u*state.denominator,
        c*state.previous+d*state.current+v*state.denominator,
        s*state.denominator).endpoint()


def certify(source, target_frame, fixed_actions=None, bits=None,
            progress_every=10000):
    check_metadata(source)
    length = target_frame-source['horizon']
    if length < 0 or (fixed_actions is not None and len(fixed_actions) != length):
        raise ValueError('invalid tail length')
    bits = bits or precision_bits(target_frame, length)
    state = exact_state(source)
    previous, current, scale = initial_intervals(state, bits)
    if (previous[0] < -110*scale or previous[1] > 80*scale or
            current[0] < -110*scale or current[1] > 80*scale):
        raise ValueError('base endpoint enclosure not safe')
    actions, turns = [], []
    started = time.monotonic()
    for offset in range(length):
        frame = state.frame+offset+1
        if fixed_actions is None:
            if not 42500 <= (500+frame)%180000 <= 137500:
                raise ValueError('automatic extension outside easy phase')
            candidates = (-1, 0, 1)
        else:
            candidates = (fixed_actions[offset],)
        choices = []
        for action in candidates:
            if type(action) is not int or action not in (-1, 0, 1):
                raise ValueError('invalid tail action')
            result = interval_step(previous, current, scale, frame, action)
            if result is not None:
                choices.append((result[2], -abs(action), action, result))
        if not choices:
            raise ValueError(f'tail not certified at frame {frame}; '
                             'unsafe action or inconclusive enclosure')
        _, _, action, (following, wrap, _) = max(choices)
        actions.append(action)
        turns.append(wrap)
        previous, current = current, following
        if progress_every and frame%progress_every == 0:
            print(json.dumps(dict(frame=frame, phase='integer_interval_check',
                elapsed_seconds=round(time.monotonic()-started, 2))), flush=True)
    endpoint = exact_endpoint(state, actions, turns)
    result = dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from original start',
        horizon=target_frame, q0='501/500', initial_pair=['-1', '0'],
        actions=source['actions']+actions, final_pair_hex=endpoint,
        source_certificate='verified base plus integer interval certified tail',
        tail_policy='safe integer enclosures and exact affine product tree')
    return result, dict(ok=True, horizon=target_frame, added_actions=length,
        precision_bits=bits, all_tail_angles_enclosed_in_safe_arc=True,
        exact_endpoint_computed=True,
        finite_survival_proven_given_verified_base=True,
        infinite_survival_proven=False,
        elapsed_seconds=round(time.monotonic()-started, 2))


def verify(source, candidate):
    check_metadata(candidate)
    if candidate['actions'][:source['horizon']] != source['actions']:
        raise ValueError('candidate does not extend verified base')
    rebuilt, report = certify(source, candidate['horizon'],
        fixed_actions=candidate['actions'][source['horizon']:])
    if rebuilt['final_pair_hex'] != candidate['final_pair_hex']:
        return dict(ok=False, reason='wrong_final_pair_hex')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--base-sha256', required=True)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--target-frame', type=int)
    task.add_argument('--verify', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--report-output', type=Path)
    args = parser.parse_args()
    source = checked_source(args.base, args.base_sha256)
    if args.verify:
        candidate_raw = args.verify.read_bytes()
        report = verify(source, json.loads(candidate_raw))
        report['candidate_path'] = str(args.verify.resolve())
        report['candidate_sha256'] = hashlib.sha256(candidate_raw).hexdigest()
    else:
        if not args.output:
            parser.error('--output required for extension')
        certificate, report = certify(source, args.target_frame)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(certificate, indent=2), encoding='utf-8')
        report['output'] = str(args.output)
    report['verified_base_path'] = str(args.base.resolve())
    report['verified_base_sha256'] = args.base_sha256.lower()
    if args.report_output:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not report['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
