"""Endpoint-independent restart action residues and finite growth diagnostics.

The two first action generators depend on the frame but not the base pair
or its denominator.  Later residues are an exact ternary-history projection
that deliberately ignores intermediate safety and integer fibers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from certified_history_residue_lift import (
    D, T, HistoryLattice, lattice_coordinates, lower_to_hnf,
)


def restart_action_generators(base_frame: int):
    if type(base_frame) is not int or base_frame < 0:
        raise ValueError("nonnegative integer base frame required")
    q1, q2 = 501 + base_frame, 502 + base_frame
    c2 = 2 * D + q2
    unit_basis = lower_to_hnf(360 * D * D, 360 * D * c2,
                              360 * D * D)
    wrap1 = (360 * D * D, 360 * D * c2)
    wrap2 = (0, 360 * D * D)
    g1 = tuple(value % T for value in lattice_coordinates(
        unit_basis, tuple(q1 * value for value in wrap1)))
    g2 = tuple(value % T for value in lattice_coordinates(
        unit_basis, tuple(q2 * value for value in wrap2)))
    return g1, g2


def first_two_residues(base_frame: int):
    g1, g2 = restart_action_generators(base_frame)
    return {((a * g1[0] + b * g2[0]) % T,
             (a * g1[1] + b * g2[1]) % T)
            for a in (-1, 0, 1) for b in (-1, 0, 1)}


def relaxed_residue_counts(base_frame: int, start_residues, updates: int):
    """Exact residue projection after restart, with safety dropped."""
    if type(updates) is not int or updates < 2:
        raise ValueError("updates must be at least two")
    lattice = HistoryLattice.restart(base_frame, (-1, 0), 1)
    current = set(start_residues)
    counts = {2: len(current)}
    for elapsed in range(3, updates + 1):
        transfer = lattice.advance()
        current = {transfer.residue_step(residue, action)
                   for residue in current for action in (-1, 0, 1)}
        lattice = transfer.target
        counts[elapsed] = len(current)
    return counts


def report(audited_restart: dict, updates: int = 100):
    if (audited_restart.get("kind") != "audited_true_start_history_lift_restart_v1"
            or audited_restart.get("ok") is not True
            or audited_restart.get("exact_original_start_prefix_audited") is not True):
        raise ValueError("audited original-start restart required")
    frame = audited_restart["certified_frame"]
    g1, g2 = restart_action_generators(frame)
    all_nine = first_two_residues(frame)
    safe = {tuple(residue) for residue in audited_restart["restart_residues"]}
    for action1, action2 in audited_restart["restart_safe_two_action_words"]:
        expected = ((action1 * g1[0] + action2 * g2[0]) % T,
                    (action1 * g1[1] + action2 * g2[1]) % T)
        if expected not in safe:
            raise ArithmeticError("audited safe prefix disagrees with generators")
    if not safe or not safe <= all_nine:
        raise ArithmeticError("audited safe residue lies outside all nine")
    all_counts = relaxed_residue_counts(frame, all_nine, updates)
    safe_counts = relaxed_residue_counts(frame, safe, updates)
    origin_counts = relaxed_residue_counts(0, first_two_residues(0), updates)
    return dict(kind="audited_restart_residue_projection_v1",
                certified_frame=frame,
                certified_source_sha256=audited_restart["certified_source_sha256"],
                restart_action_generators=[list(g1), list(g2)],
                all_two_action_residues=len(all_nine),
                audited_safe_two_action_residues=len(safe),
                local_updates_checked=updates,
                all_action_relaxed_max=max(all_counts.values()),
                first_local_count_exceeding_162=next(
                    (elapsed for elapsed, count in all_counts.items()
                     if count > 162), None),
                audited_safe_prefix_relaxed_max=max(safe_counts.values()),
                origin_restart_relaxed_max=max(origin_counts.values()),
                all_action_count_at_step_6=all_counts.get(6),
                safety_after_two_updates_enforced=False,
                original_start_infinite_survival_proven=False,
                all_future_induction_proven=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audited_restart", type=Path)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    audited = json.loads(args.audited_restart.read_text(encoding="utf-8"))
    result = report(audited, args.updates)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
