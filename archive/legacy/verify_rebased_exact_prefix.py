"""Verify a new exact path using a previously fully verified q=720 base.

The pinned base file was independently replayed from (-1,0).  This verifier
finds the first changed action, reverses the base to that frame, and then
independently replays every changed action with integer arithmetic.  Its
conclusion is conditional on the pinned base certificate's prior full replay.
"""

import argparse
import hashlib
import json
from pathlib import Path

import gmpy2


BASE_SHA256 = '9930933b0e91f6422f86e4212b1c80c575aaa4b0a1db95ab2385ac33e97de321'
D = 150000


def parse_endpoint(pair):
    (first, second) = pair
    def parse(record):
        return (gmpy2.mpz(record['numerator'], 16),
                gmpy2.mpz(record['denominator'], 16))
    (pn, pd), (cn, cd) = parse(first), parse(second)
    denominator = gmpy2.lcm(pd, cd)
    return [pn * (denominator // pd), cn * (denominator // cd), denominator]


def wrap(raw, denominator):
    half = 180 * denominator
    period = 360 * denominator
    if -10 * period <= raw <= 10 * period:
        while raw >= half:
            raw -= period
        while raw < -half:
            raw += period
        return raw
    turns = (raw + half) // period
    return raw - turns * period


def encoded(numerator, denominator):
    common = gmpy2.gcd(numerator, denominator)
    numerator //= common
    denominator //= common
    return dict(numerator=('-' if numerator < 0 else '') +
                          gmpy2.digits(abs(numerator), 16),
                denominator=gmpy2.digits(denominator, 16))


def verify(base_path, candidate_path, base_sha256=BASE_SHA256):
    raw = base_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != base_sha256.lower():
        return dict(ok=False, reason='base_hash_does_not_match_verified_artifact')
    base = json.loads(raw)
    candidate = json.loads(candidate_path.read_text(encoding='utf-8'))
    for certificate in (base, candidate):
        actions = certificate.get('actions')
        if (certificate.get('kind') != 'exact_true_start_action_prefix_v1' or
                certificate.get('initial_pair') != ['-1','0'] or
                certificate.get('q0') != '501/500' or
                not isinstance(actions, list) or
                certificate.get('horizon') != len(actions) or
                any(type(action) is not int or action not in (-1,0,1)
                    for action in actions)):
            return dict(ok=False, reason='invalid_certificate_format')
    common = 0
    while (common < min(base['horizon'], candidate['horizon']) and
           base['actions'][common] == candidate['actions'][common]):
        common += 1
    if candidate['horizon'] < common:
        return dict(ok=False, reason='candidate_shorter_than_shared_prefix')
    previous, current, denominator = parse_endpoint(base['final_pair_hex'])
    for frame in range(base['horizon'], common, -1):
        q_numerator = 500 + frame
        new_denominator = D * denominator
        raw = ((2 * D + q_numerator) * previous - D * current +
               base['actions'][frame - 1] * 300 * q_numerator * denominator)
        earlier = wrap(raw, new_denominator)
        if not -110 * new_denominator <= earlier <= 80 * new_denominator:
            return dict(ok=False, reason='base_reverse_unsafe', frame=frame)
        previous, current, denominator = earlier, D * previous, new_denominator
    for frame in range(common + 1, candidate['horizon'] + 1):
        q_numerator = 500 + frame
        new_denominator = D * denominator
        raw = ((2 * D + q_numerator) * current - D * previous +
               candidate['actions'][frame - 1] * 300 * q_numerator * denominator)
        following = wrap(raw, new_denominator)
        if not -110 * new_denominator <= following <= 80 * new_denominator:
            return dict(ok=False, reason='candidate_action_unsafe', frame=frame)
        previous, current, denominator = D * current, following, new_denominator
    endpoint = [encoded(previous, denominator), encoded(current, denominator)]
    if endpoint != candidate.get('final_pair_hex'):
        return dict(ok=False, reason='wrong_final_pair_hex')
    return dict(ok=True, common_prefix=common,
                reversed_base_steps=base['horizon'] - common,
                checked_candidate_steps=candidate['horizon'] - common,
                horizon=candidate['horizon'],
                true_start_finite_survival_proven_given_verified_base=True,
                infinite_survival_proven=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--base', type=Path,
        default=Path('measurements/infinite_survival/'
                     'true_start_exact_prefix_q720_plus4.json'))
    parser.add_argument('--base-sha256', default=BASE_SHA256,
                        help='SHA-256 of a separately verified base certificate')
    args = parser.parse_args()
    result = verify(args.base, args.candidate, args.base_sha256)
    print(json.dumps(result, indent=2))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
