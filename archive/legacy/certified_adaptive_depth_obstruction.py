"""Exact symbolic obstructions to current-cycle depth lookahead families.

No astronomical cycle index or trap denominator is materialized. The
all-N delayed-trap theorem supplies the exact trajectories. Integer
arithmetic locates a failed one-step cover of the proposed family.
This does not settle reachability from the original start.
"""

import argparse
import json
from pathlib import Path

from certified_delayed_trap_family import D, MIN_N, uniform_proof


PERIOD = 180000
CENTER_PHASE = 42500


def depth(value):
    """Composite-base divisibility depth; zero has no finite depth."""
    if type(value) is not int or value == 0:
        raise ValueError('nonzero integer required')
    value, result = abs(value), 0
    while value % D == 0:
        value //= D
        result += 1
    return result


def construction(shifts=(1, 2), constant=16, scale=1):
    """Refute H(k)=constant+scale*max_s depth(k+s).

    Positive shifts ensure k+s is nonzero at every positive cycle. The
    symbolic target is K=D**N-2. Offset u means current cycle K-u.
    """
    shifts = tuple(shifts)
    if (not shifts or any(type(s) is not int or s < 0 for s in shifts)
            or type(constant) is not int or constant < 1
            or type(scale) is not int or scale < 0):
        raise ValueError('nonempty nonnegative integer shifts, positive constant, nonnegative scale required')
    shifts = tuple(sorted(set(shifts)))
    modulus, bound = D, 1
    while modulus <= len(shifts)+1:
        modulus *= D
        bound += 1
    forbidden = {(s-2) % modulus for s in shifts}
    residue = next(r for r in range(1, len(shifts)+2)
                   if r % modulus not in forbidden)
    signature = {str(s): depth(s-2-residue) for s in shifts}
    source_horizon = constant+scale*max(signature.values())
    minimum_r = max(1, (max(MIN_N-1, source_horizon)//PERIOD)+1,
                    max(abs(s-2) for s in shifts))
    r = residue+max(0, (minimum_r-residue+modulus-1)//modulus)*modulus
    n = PERIOD*r
    if not (n >= max(MIN_N, bound) and source_horizon < n
            and all(depth(s-2-r) == signature[str(s)] < bound for s in shifts)):
        raise ArithmeticError('source signature or membership failed')

    def horizon(offset):
        # |s-2-offset|<=2r<D**(N-1): its nonzero depth is <N.
        depths = [n if s-2-offset == 0 else depth(s-2-offset)
                  for s in shifts]
        return constant+scale*max(depths)

    # A huge constant can imply a huge r. Avoid visiting cycles where all
    # possible nonzero depth horizons are smaller than the remaining time.
    # For 1<=|s-2-u|<=2r, depth <= floor(log_D(2r)).
    max_nonzero_depth, power = 0, D
    while power <= 2*r:
        max_nonzero_depth += 1
        power *= D
    ordinary_bound = constant+scale*max_nonzero_depth
    first_possible = max(0, (ordinary_bound+PERIOD-1-CENTER_PHASE)//PERIOD)
    exceptional_offsets = [s-2 for s in shifts if 0 <= s-2 <= r]
    start_offset = min(r, max([first_possible]+exceptional_offsets))
    failure = None
    for offset in range(start_offset, -1, -1):
        first_phase = CENTER_PHASE if offset == r else 0
        last_phase = CENTER_PHASE if offset == 0 else PERIOD-1
        h = horizon(offset)
        if h < PERIOD*offset+CENTER_PHASE-last_phase:
            continue
        phase = max(first_phase, PERIOD*offset+CENTER_PHASE-h)
        if phase > last_phase:
            raise ArithmeticError('bad first failure phase')
        if phase > first_phase:
            previous_offset, previous_phase = offset, phase-1
        else:
            if offset == r:
                raise ArithmeticError('source is not in candidate')
            previous_offset, previous_phase = offset+1, PERIOD-1
        remaining = PERIOD*previous_offset+CENTER_PHASE-previous_phase
        previous_horizon, next_horizon = horizon(previous_offset), h
        if not (previous_horizon < remaining <= n
                and next_horizon >= remaining-1):
            raise ArithmeticError('one-step future cover obstruction failed')
        failure = dict(previous_cycle_offset=previous_offset,
            previous_phase=previous_phase, next_cycle_offset=offset,
            next_phase=phase, previous_horizon=previous_horizon,
            next_horizon=next_horizon, universally_fatal_remaining_steps=remaining,
            available_safe_zero_past_steps=n-1+(n-remaining),
            available_safe_zero_future_steps=remaining-1,
            no_action_has_next_horizon_safe_future=True)
        break
    if failure is None:
        raise ArithmeticError('finite trap endpoint was never excluded')
    return dict(shifts=list(shifts), constant=constant, scale=scale,
        residue_modulus=modulus, avoided_residue=residue,
        source_cycle_offset=r, trap_horizon=n,
        target_cycle='150000^N-2', source_cycle='150000^N-2-r',
        source_phase=CENTER_PHASE, source_depth_signature=signature,
        source_horizon=source_horizon,
        source_has_required_safe_past_and_future=True,
        first_failed_cover=failure,
        magnitude_ceil_log_at_source=n,
        horizon_16_plus_ceil_log_excludes_this_trap=True)


def proof_report():
    base = uniform_proof()
    if not base['every_N_action_word_fails_at_or_before_last_step']:
        raise ArithmeticError('delayed trap premise unavailable')
    return dict(kind='exact_current_depth_adaptive_induction_obstruction_v1',
        ok=True, base_theorem_kind=base['kind'],
        universal_scope='all finite nonempty sets S of nonnegative integer shifts; all integer C>=1, b>=0',
        refuted_horizon='H(k)=C+b*max_{s in S} max{e:150000^e divides k+s}',
        broader_theorem='any finite-valued horizon depending only on a finite current depth signature and cycle phase cannot define a controlled invariant past/future family',
        symbolic_construction='choose bounded depth signature, r in its residue class, N=180000*r, K=150000^N-2',
        invariant_cover_refuted=True,
        examples=[construction(), construction((2,),1200,1),
                  construction((1,2),50000,2), construction((0,1,2,17),10**12,3)],
        horizon_16_plus_ceil_log_candidate_status='this resonant family excluded, but a separate cycle-1 counterexample refutes the candidate',
        separate_log_counterexample_checker='certified_log_horizon_counterexample.py',
        true_start_trap_reachability_proven=False,
        true_start_infinite_survival_proven=False,
        true_start_extinction_proven=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = proof_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
