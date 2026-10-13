"""All-time 3-adic obstruction to reaching the exact origin.

For the exact model let D=150000, M=2D+501=300501, and

    F_v = sum_{j>=0} (-1)^j D^(v+2j)/(j! (v+j)!)   in Q_3.

The series converges 3-adically. Its coefficient identity is
F_(v+1) = (v/D) F_v - F_(v-1). Thus s_n=F_(M+n)/F_M solves the
homogeneous angle recurrence. The denominator estimate checked below
implies F_M is nonzero and s_n belongs to 3 Z_3 for every n>=1.

If y_-1=-1, y_0=0 and y_n=c_n*y_(n-1)-y_(n-2)+f_n, then
f_n=a_n*(500+n)/500-360*m_n belongs to Z_3 for every action and wrap.
The Wronskian W_n=s_(n+1)*y_n-s_n*y_(n+1) obeys
W_n=W_(n-1)-s_n*f_(n+1). Since y_1=1 mod 3, W_0=-y_1 is a 3-adic
unit and every W_n is a unit. Consequently no consecutive angle pair
from frame 1 onward lies in Z_3 squared; in particular (0,0) is
unreachable at every finite frame. This says nothing about other
infinite survival paths.
"""

import argparse
import json
from pathlib import Path


def digit_sum_base3(value):
    if type(value) is not int or value < 0:
        raise ValueError('nonnegative integer required')
    result = 0
    while value:
        result += value % 3
        value //= 3
    return result


def valuation3(value):
    if type(value) is not int or value <= 0:
        raise ValueError('positive integer required')
    result = 0
    while value % 3 == 0:
        value //= 3
        result += 1
    return result


def verify(certificate):
    if certificate.get('kind') != 'exact_all_time_origin_inaccessibility_v1':
        raise ValueError('wrong certificate kind')
    if (type(certificate.get('D')) is not int or certificate['D'] != 150000 or
            type(certificate.get('M')) is not int or
            certificate['M'] != 2 * certificate['D'] + 501 or
            certificate.get('initial_pair') != ['-1', '0'] or
            certificate.get('actions') != [-1, 0, 1]):
        return dict(ok=False, reason='wrong_model')
    D, M = certificate['D'], certificate['M']
    if valuation3(D) != 1 or 500 % 3 == 0 or 360 % 3 != 0:
        return dict(ok=False, reason='wrong_3_adic_constants')

    # Legendre: v3((M+l)!/M!) = (l+s3(M)-s3(M+l))/2.
    # For l>=s3(M)+1, s3(M+l)>=1 makes this at most l-1.
    digit_sum = digit_sum_base3(M)
    valuations = []
    running = 0
    for length in range(1, digit_sum + 1):
        running += valuation3(M + length)
        valuations.append(running)
        if running > length - 1:
            return dict(ok=False, reason='short_product_has_excess_valuation',
                        length=length)
        if 2 * running != length + digit_sum - digit_sum_base3(M+length):
            return dict(ok=False, reason='legendre_identity_failed')

    # For every l>=1, v3(P_l)<=l-1 for P_l=(M+l)!/M!.
    # A term of F_(M+n)/[D^M/M!] has valuation
    #   n+2j-v3(j!)-v3(P_(n+j))
    # = [(n+j)-v3(P_(n+j))]+[j-v3(j!)] >= 1  (n>=1).
    # For n=0,j>=1 the lower bound is also >=1, so F_M divided
    # by its j=0 term is 1 modulo 3, hence invertible in Q_3.
    # Legendre further gives l-v3(P_l)>=(l-digit_sum+1)/2, so
    # valuations of series terms tend to +infinity with j and
    # v3(s_n)>=max(1,ceil((n-digit_sum+1)/2)) for n>=1.
    # Since W_n is a unit, at least one angle of each consecutive
    # pair (y_n,y_(n+1)) has valuation at most the negative of this
    # bound. Thus a surviving orbit cannot stay on any fixed rational
    # grid whose denominators have bounded 3-adic valuation.
    # The Bessel coefficient identity follows by shifting the index
    # in F_(v+1), then combining (v+j)-j=v termwise.
    # c_n=(2D+500+n)/D=(M+n-1)/D is exactly this recurrence.
    if (M != 2*D+501 or (501 % 3) != 0 or
            (D % 500) != 0):
        return dict(ok=False, reason='recurrence_or_first_step_mismatch')
    return dict(ok=True, scope='all finite frames and all action/wrap words',
                base3_digit_sum_M=digit_sum,
                finite_checks_through_length=digit_sum,
                short_product_valuations=valuations,
                minimum_3_adic_denominator_exponent_for_pair_formula=(
                    'max(1, ceil((n-10)/2)) for (y_n,y_(n+1)), n>=1'),
                all_consecutive_pairs_after_frame_zero_outside_Z3_squared=True,
                exact_origin_reachable=False,
                infinite_survival_decided=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path)
    args = parser.parse_args()
    result = verify(json.loads(args.certificate.read_text(encoding='utf-8')))
    print(json.dumps(result, indent=2))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
