"""Exact two-update center viability as an integer-fiber arithmetic formula.

At fixed k, the first canonical wrap and the three center outcomes are
integer-linear expressions with division by positive constants.  The
formula is suitable for restricting a proposed history-fiber invariant;
it is not itself an all-future invariant.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from certified_center_pulse_cover import D, SAFE_HI, SAFE_LO, update, safe
from certified_history_residue_lift import HistoryLattice, T, restart_residues
from certified_integer_fiber_cover import z3


def center_cycle_at_source_frame(frame: int) -> int:
    numerator = frame + 502
    if type(frame) is not int or numerator % 180000 or numerator < 180000:
        raise ValueError("frame must equal F_k-2 for a positive cycle k")
    return numerator // 180000


def exact_center_outcomes(k: int, pair: tuple[F, F]) -> dict:
    """Independent Fraction replay of all nine center action words."""
    if type(k) is not int or k < 1 or not safe(pair):
        raise ValueError("positive cycle and safe pair required")
    source_frame = 180000 * k - 502
    nominal = update(pair, source_frame + 1, 0)
    stripe = (SAFE_LO + F(1, 500) <= nominal[1]
              <= SAFE_HI - F(1, 500))
    first_safe = {}
    center_safe = {}
    for a in (-1, 0, 1):
        first = update(pair, source_frame + 1, a)
        first_safe[a] = safe(first)
        center_safe[a] = (
            safe(update(first, source_frame + 2, 0)) if first_safe[a]
            else False
        )
        if first_safe[a]:
            for b in (-1, 1):
                assert safe(update(first, source_frame + 2, b)) == center_safe[a]
    return dict(stripe=stripe, first_safe=first_safe,
                center_safe=center_safe,
                dead_in_stripe=stripe and not any(center_safe.values()))


def center_formula(k: int, denominator: int, x, y):
    """Return (safe source, nominal stripe, three center-safe formulas).

    x,y are integer numerators over a shared positive denominator and
    may be Z3 affine expressions in history-fiber integer coordinates.
    Action b at the center is omitted because its effect is 360*k degrees.
    """
    if z3 is None:
        raise RuntimeError("z3-solver is required")
    if type(k) is not int or k < 1 or type(denominator) is not int or denominator < 1:
        raise ValueError("positive cycle and denominator required")
    n = denominator
    q1 = 180000 * k - 1
    q2 = 180000 * k
    first_denominator = D * n
    center_denominator = D * first_denominator
    raw0 = (2 * D + q1) * y - D * x
    first_turns = (raw0 + 180 * first_denominator) / (360 * first_denominator)
    first_zero = raw0 - 360 * first_denominator * first_turns
    source_safe = z3.And(-110 * n <= x, x <= 80 * n,
                         -110 * n <= y, y <= 80 * n)
    stripe = z3.And(-110 * first_denominator + 300 * n <= first_zero,
                    first_zero <= 80 * first_denominator - 300 * n)
    center_safe = {}
    for a in (-1, 0, 1):
        first_angle = first_zero - a * 300 * n
        raw_center = (2 * D + q2) * first_angle - D * D * y
        center_turns = ((raw_center + 180 * center_denominator)
                        / (360 * center_denominator))
        final_angle = raw_center - 360 * center_denominator * center_turns
        center_safe[a] = z3.And(-110 * center_denominator <= final_angle,
                                final_angle <= 80 * center_denominator)
    return source_safe, stripe, center_safe


def lifted_pair_expressions(lattice: HistoryLattice, residue, fiber):
    """Embed an exact history residue and two Z3 fiber coordinates."""
    if len(residue) != 2 or any(type(value) is not int or not 0 <= value < T
                                for value in residue):
        raise ValueError("invalid residue")
    a, b, d = (value // lattice.scale for value in lattice.basis)
    x = (lattice.offset[0]
         + lattice.scale * ((a * residue[0] + b * residue[1]) // T
                            + a * fiber[0] + b * fiber[1]))
    y = (lattice.offset[1]
         + lattice.scale * (d * residue[1] // T + d * fiber[1]))
    return x, y


def find_dead_physical_grid(k: int, denominator: int,
                            timeout_ms=30000) -> dict:
    """Find a grid point in the 2-step dead phase, if one exists."""
    if z3 is None:
        raise RuntimeError("z3-solver is required")
    if type(timeout_ms) is not int or timeout_ms < 1:
        raise ValueError("positive timeout required")
    report = dict(kind="fixed_center_phase_grid_v1", k=k,
                  denominator=denominator, all_future_induction_proven=False)
    # A small direct scan gives an independently checkable witness before
    # calling the integer solver. It is an existence search only.
    if denominator == 1:
        for x_num in range(-110, 81):
            if exact_center_outcomes(k, (F(x_num), F(0)))["dead_in_stripe"]:
                report.update(status="dead_grid_point_found",
                              numerators=[str(x_num), "0"],
                              approx_pair=[float(x_num), 0.0],
                              method="direct_finite_scan",
                              independently_replayed=True)
                return report
    x, y = z3.Ints("physical_x physical_y")
    source_safe, stripe, center_safe = center_formula(k, denominator, x, y)
    solver = z3.Solver()
    solver.set(timeout=timeout_ms)
    solver.add(source_safe, stripe)
    solver.add(*[z3.Not(center_safe[a]) for a in (-1, 0, 1)])
    result = solver.check()
    if result == z3.unknown:
        report.update(status="unknown", reason=solver.reason_unknown())
        return report
    if result == z3.unsat:
        report.update(status="no_dead_grid_point")
        return report
    model = solver.model()
    numerators = (model.eval(x).as_long(), model.eval(y).as_long())
    pair = tuple(F(value, denominator) for value in numerators)
    if not exact_center_outcomes(k, pair)["dead_in_stripe"]:
        raise ArithmeticError("SMT grid witness did not replay")
    report.update(status="dead_grid_point_found",
                  numerators=[str(value) for value in numerators],
                  approx_pair=[float(value) for value in pair],
                  independently_replayed=True)
    return report


def find_dead_lifted_fiber(lattice: HistoryLattice, residue,
                           source_rows=(), timeout_ms=30000):
    """Look for a source cell's dead point inside the nominal stripe.

    SAT is independently replayed. UNSAT proves absence only for this
    fixed k, history residue, and supplied integer-fiber source cell.
    """
    if z3 is None:
        raise RuntimeError("z3-solver is required")
    k = center_cycle_at_source_frame(lattice.frame)
    if type(timeout_ms) is not int or timeout_ms < 1:
        raise ValueError("positive timeout required")
    if any(len(row) != 3 or any(type(value) is not int for value in row)
           for row in source_rows):
        raise ValueError("integer halfplane rows required")
    ux, uy = z3.Ints("center_fiber_x center_fiber_y")
    x, y = lifted_pair_expressions(lattice, residue, (ux, uy))
    source_safe, stripe, center_safe = center_formula(k, lattice.denominator,
                                                     x, y)
    solver = z3.Solver()
    solver.set(timeout=timeout_ms)
    solver.add(source_safe, stripe)
    solver.add(*[u * ux + v * uy <= bound for u, v, bound in source_rows])
    solver.add(*[z3.Not(center_safe[a]) for a in (-1, 0, 1)])
    result = solver.check()
    report = dict(kind="fixed_center_phase_fiber_v1", k=k,
                  frame=lattice.frame, residue=list(residue),
                  all_future_induction_proven=False)
    if result == z3.unknown:
        report.update(status="unknown", reason=solver.reason_unknown())
        return report
    if result == z3.unsat:
        report.update(status="no_dead_fiber_in_cell")
        return report
    model = solver.model()
    fiber = (model.eval(ux).as_long(), model.eval(uy).as_long())
    x_num = model.eval(x).as_long()
    y_num = model.eval(y).as_long()
    pair = (F(x_num, lattice.denominator), F(y_num, lattice.denominator))
    replay = exact_center_outcomes(k, pair)
    if not replay["dead_in_stripe"]:
        raise ArithmeticError("SMT dead fiber did not replay in exact physics")
    report.update(status="dead_fiber_found", fiber=[str(value) for value in fiber],
                  approx_pair=[float(value) for value in pair],
                  replayed_dead_in_stripe=True)
    return report


def sample_report() -> dict:
    grids = [find_dead_physical_grid(k, 1) for k in (1, 88, 35415, 150000)]
    k = 1
    source_frame = 180000 * k - 502
    base_frame = source_frame - 2
    lattice = HistoryLattice.restart(base_frame, (-1, 0), 1)
    residues, prefixes = restart_residues(lattice, base_frame, (-1, 0), 1)
    lifted = [find_dead_lifted_fiber(lattice, residue)
              for residue in sorted(residues)]
    return dict(kind="center_phase_integer_fiber_examples_v1",
                fixed_grid_examples=grids,
                illustrative_restart=dict(
                    base_frame=base_frame, base_pair=[-1, 0],
                    source_frame=source_frame,
                    safe_two_action_prefix_count=len(prefixes),
                    safe_residue_count=len(residues),
                    checked_cell_count=len(lifted),
                    all_cells_no_dead_fiber_in_stripe=all(
                        item["status"] == "no_dead_fiber_in_cell"
                        for item in lifted),
                    original_start_reachability_proven=False),
                all_future_induction_proven=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = sample_report()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
