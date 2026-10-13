"""Classify and independently verify an exact true-start q=1080 witness."""

import argparse
import hashlib
import json
from pathlib import Path

import gmpy2

from verify_rebased_exact_prefix import parse_endpoint, verify


BASE = Path('measurements/infinite_survival/'
            'true_start_exact_prefix_q1024_point2.json')
BASE_SHA256 = ('812ace7ba3286147c35754482769334a1b29aa893eb023d7938a42f0933630ec')
STRIPS = {m:(-110+360*m,80+360*m) for m in (-2,-1,0,1)}


def classify_center_endpoint(previous, current, denominator, last_action):
    """Recover frame 539499 and its strip from the safe frame 539500 pair."""
    Y,Z,N = map(gmpy2.mpz,(previous,current,denominator))
    if N <= 0 or last_action not in (-1,0,1):
        raise ValueError('invalid endpoint or action')
    M = 5*N
    inverse_raw = 28*Y-5*Z+5400*last_action*N
    x = inverse_raw-360*M*((inverse_raw+180*M)//(360*M))
    if not (-110*M <= x <= 80*M and
            -110*N <= Y <= 80*N and -110*N <= Z <= 80*N):
        raise ValueError('endpoint has no safe center predecessor')
    center_raw = 28*Y-x
    matches = [m for m,(lo,hi) in STRIPS.items()
               if lo*M <= center_raw <= hi*M]
    if len(matches) != 1:
        raise ValueError('center predecessor is outside the four strips')
    turn = matches[0]
    if center_raw-360*turn*M != 5*Z:
        raise ValueError('forward center map differs from endpoint')
    return dict(turn=turn, previous_numerator=x,
                current_numerator=5*Y, denominator=M,
                raw_numerator=center_raw,
                lower_margin=center_raw-STRIPS[turn][0]*M,
                upper_margin=STRIPS[turn][1]*M-center_raw)


def verify_intersection(candidate_path, base_path=BASE,
                        base_sha256=BASE_SHA256):
    candidate_path,base_path = Path(candidate_path),Path(base_path)
    if hashlib.sha256(base_path.read_bytes()).hexdigest() != base_sha256:
        return dict(ok=False,reason='base_hash_mismatch')
    provenance = verify(base_path,candidate_path,base_sha256)
    if not provenance['ok']:
        return provenance
    candidate = json.loads(candidate_path.read_text(encoding='utf-8'))
    if candidate['horizon'] != 539500:
        return dict(ok=False,reason='wrong_center_frame')
    previous,current,denominator = parse_endpoint(candidate['final_pair_hex'])
    intersection = classify_center_endpoint(
        previous,current,denominator,candidate['actions'][-1])
    M = intersection['denominator']
    return dict(ok=True,center_q='1080',center_frame=539500,
                precenter_frame=539499,turn=intersection['turn'],
                strict_interior=(intersection['lower_margin'] > 0 and
                                 intersection['upper_margin'] > 0),
                precenter_pair_approx=[
                    float(gmpy2.mpfr(intersection[key])/gmpy2.mpfr(M))
                    for key in ('previous_numerator','current_numerator')],
                center_raw_approx=float(
                    gmpy2.mpfr(intersection['raw_numerator'])/gmpy2.mpfr(M)),
                checked_candidate_steps=provenance['checked_candidate_steps'],
                base_sha256=base_sha256,
                certificate_sha256=hashlib.sha256(
                    candidate_path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('--base',type=Path,default=BASE)
    parser.add_argument('--base-sha256',default=BASE_SHA256)
    args = parser.parse_args()
    result = verify_intersection(args.candidate,args.base,args.base_sha256)
    print(json.dumps(result,indent=2))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
