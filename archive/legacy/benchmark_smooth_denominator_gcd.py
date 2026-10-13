"""Compare exact GCD methods on a pinned endpoint with 2, 3, 5 denominators.

This is a performance experiment, not a new survival certificate.
The running range expansion is not modified by this script.
"""

import argparse
import json
import time
from pathlib import Path

import gmpy2

from certified_fast_tail import checked_source


def smooth_gcd(numerator, denominator):
    if denominator <= 0:
        raise ValueError('positive denominator required')
    twos = denominator.bit_scan1()
    rest = denominator >> twos
    rest, threes = gmpy2.remove(rest, 3)
    rest, fives = gmpy2.remove(rest, 5)
    if rest != 1:
        raise ValueError('denominator has factors other than 2, 3, 5')
    if numerator == 0:
        return denominator
    absolute = abs(numerator)
    common_twos = min(twos, absolute.bit_scan1())
    _, numerator_threes = gmpy2.remove(absolute, 3)
    _, numerator_fives = gmpy2.remove(absolute, 5)
    return ((gmpy2.mpz(1) << common_twos) *
            gmpy2.mpz(3)**min(threes, numerator_threes) *
            gmpy2.mpz(5)**min(fives, numerator_fives))


def benchmark(source_path, source_hash, unreduced_steps=95000):
    source = checked_source(source_path, source_hash)
    pair = source['final_pair_hex'][1]
    numerator = gmpy2.mpz(pair['numerator'], 16)
    denominator = gmpy2.mpz(pair['denominator'], 16)
    common = gmpy2.mpz(150000)**unreduced_steps
    records = []
    for name, factor in [('stored_endpoint', gmpy2.mpz(1)),
                         ('same_ratio_with_unreduced_tail', common)]:
        n, d = numerator*factor, denominator*factor
        row = dict(case=name, denominator_bits=d.bit_length())
        print(json.dumps(dict(event='benchmark_started', **row)), flush=True)
        started = time.monotonic()
        reference = gmpy2.gcd(n, d)
        row['generic_gcd_seconds'] = round(time.monotonic()-started, 4)
        print(json.dumps(dict(event='generic_gcd_finished', **row)), flush=True)
        started = time.monotonic()
        candidate = smooth_gcd(n, d)
        row['smooth_gcd_seconds'] = round(time.monotonic()-started, 4)
        row['same_gcd'] = candidate == reference
        if not row['same_gcd']:
            raise AssertionError('GCD results differ')
        records.append(row)
        print(json.dumps(dict(event='benchmark_finished', **row)), flush=True)
    return dict(kind='smooth_denominator_gcd_performance_experiment_v1',
                source_path=str(source_path.resolve()),
                source_sha256=source_hash.lower(), source_frame=source['horizon'],
                unreduced_steps=unreduced_steps, records=records,
                survival_proof_added=False, live_worker_modified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--unreduced-steps', type=int, default=95000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.unreduced_steps < 0:
        parser.error('unreduced steps must be nonnegative')
    report = benchmark(args.source, args.source_sha256, args.unreduced_steps)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
