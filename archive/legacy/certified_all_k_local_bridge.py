"""Check an explicit shrinking zero-centered bridge across every q=360*k.

This is a local nine-update theorem.  It does not connect consecutive 360-q
boundaries, and it does not show that the original start enters its tiny box.
"""
import argparse
import json
from pathlib import Path

import sympy as sp

from certified_uniform_induction import T,polynomial,universally_leq


def verify_all_k_local_bridge(certificate):
    if certificate.get('kind')!='exact_all_k_zero_bridge_v1':
        raise ValueError('unsupported certificate kind')
    k0=certificate['k0'];half=certificate['half_frames']
    if type(k0) is not int or k0<1 or type(half) is not int or half<1:
        raise ValueError('positive integer k0 and half_frames required')
    horizon=2*half+1
    bound=polynomial(certificate['supnorm_bound'])
    if not universally_leq(1,bound,k0):
        return dict(ok=False,reason='bound_not_above_one')
    radii=[bound**(frame-horizon) for frame in range(horizon+1)]
    for frame in range(horizon):
        q=360*T+sp.Rational(frame-half,500)
        coefficient=2+q/300
        # For |previous|,|current|<=R, action=0 gives
        # |next raw angle| <= (coefficient+1)*R.  The next box permits
        # R_next=bound*R.  R_next<=1 guarantees no wrap and safe angles.
        conditions=((0,coefficient),
                    (coefficient+1,bound),
                    (radii[frame],radii[frame+1]),
                    (radii[frame+1],1))
        if not all(universally_leq(lo,hi,k0) for lo,hi in conditions):
            return dict(ok=False,reason='unproved_step',step=frame)
    return dict(ok=True,k0=k0,horizon=horizon,
        entrance_half_width=f"1/({str(bound).replace('t','k')})**{horizon}",
        all_k_local_bridge_proven=True,
        true_start_reachability_proven=False,
        full_q_cycle_bridge_proven=False,
        scope=('for every integer k>=k0, all points in the initial box '
               'survive only the stated local updates under action 0'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate',type=Path)
    args=parser.parse_args()
    result=verify_all_k_local_bridge(json.loads(
        args.certificate.read_text(encoding='utf-8')))
    print(json.dumps(result,indent=2))
    if not result['ok']:raise SystemExit(1)


if __name__=='__main__':main()
