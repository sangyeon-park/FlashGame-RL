"""Find a short fork producing two separated reached center phases.

Starts from a verified original-start approach endpoint and an independently
verified continuation. Every proposed short branch is checked with exact
integer physics. This is a finite local fork, not a future-cycle invariant.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gmpy2

from audit_reached_center_phase import action_slice, safe_center_actions
from certified_checkpoint_history_restart import terminal_pair_stream
from continue_exact_prefix import fast_pair
from exact_integer_walk import State
from search_exact_collapse_continuation import beam_propose_mpfr
from search_reached_center_phase_pair import approximate_phase, exact_phase, replay
from unattended_survival_expansion import read_json, sha256_file


def search(candidate_path: Path, max_fork_steps: int = 8,
           use_recorded_cycle_path: bool = False) -> dict:
    if type(max_fork_steps) is not int or not 1 <= max_fork_steps <= 9:
        raise ValueError("fork steps must be 1..9")
    candidate = read_json(candidate_path)
    if use_recorded_cycle_path:
        if not ((candidate.get("kind") == "audited_reached_center_phase_v1"
                 and candidate.get("exact_reached_source_and_center_replayed") is True)
                or (candidate.get("kind") == "reached_center_phase_pair_search_v1"
                    and candidate.get("status") == "exact_phase_pair_found")):
            raise ValueError("verified recorded-center source required")
        winner = None
    else:
        if (candidate.get("kind") != "reached_center_phase_pair_search_v1"
                or candidate.get("status") != "exact_phase_pair_found"):
            raise ValueError("verified two-path search result required")
        winner = next((branch for branch in candidate["branches"]
                       if branch["center_safe_first_actions"]), None)
        if winner is None:
            raise ValueError("candidate lacks a center-surviving branch")
    k = candidate["k"]
    manifest = read_json(candidate["verified_cycle_manifest"])
    if (manifest.get("status") != "verified"
            or manifest.get("center_q") != 360 * k
            or manifest.get("verification", {}).get("ok") is not True):
        raise ValueError("matching verified cycle manifest required")
    approach = next(step for step in manifest["steps"]
                    if step["stage"] == "approach")
    path = Path(approach["path"])
    if (approach["sha256"] != candidate["approach_sha256"]
            or sha256_file(path) != approach["sha256"]):
        raise ValueError("approach hash mismatch")
    pair, denominator = terminal_pair_stream(path)
    base = State(approach["horizon"], gmpy2.mpz(pair[0]),
                 gmpy2.mpz(pair[1]), gmpy2.mpz(denominator))
    source_frame = 180000 * k - 502
    bridge_sha256 = None
    if use_recorded_cycle_path:
        bridge = next(step for step in manifest["steps"]
                      if step["stage"] == "center_bridge")
        bridge_path = Path(bridge["path"])
        if sha256_file(bridge_path) != bridge["sha256"]:
            raise ValueError("recorded center bridge hash mismatch")
        actions = action_slice(bridge_path, base.frame, source_frame)
        bridge_sha256 = bridge["sha256"]
    else:
        actions = winner["actions"]
    if len(actions) != source_frame - base.frame:
        raise ValueError("wrong winning action suffix length")
    roots = {}
    state = State(base.frame, base.previous, base.current, base.denominator)
    for action in actions:
        if source_frame - max_fork_steps <= state.frame < source_frame:
            roots[source_frame - state.frame] = State(
                state.frame, state.previous, state.current, state.denominator)
        choice = state.next_for_action(action)
        if choice is None:
            raise ArithmeticError("winning approach path is not exactly safe")
        state.advance(choice[1])
    if state.frame != source_frame:
        raise ArithmeticError("winning path missed center source frame")
    result = dict(kind="reached_local_center_phase_fork_v1", k=k,
                  verified_cycle_manifest=candidate["verified_cycle_manifest"],
                  approach_sha256=approach["sha256"],
                  anchor_kind=("recorded_verified_cycle_path"
                               if use_recorded_cycle_path else "parent_winning_branch"),
                  recorded_center_bridge_sha256=bridge_sha256,
                  parent_candidate_path=str(Path(candidate_path).resolve()),
                  parent_candidate_sha256=sha256_file(candidate_path),
                  source_frame=source_frame,
                  all_future_induction_proven=False)
    for horizon in range(1, max_fork_steps + 1):
        root = roots[horizon]
        nodes = beam_propose_mpfr(root, [[]], horizon, 100, "margin",
                                  3 ** horizon, return_nodes=True)
        with gmpy2.context(precision=512):
            phases = [(phase, node) for node in nodes
                      for phase, stripe in [approximate_phase(node, k)]
                      if len(node.actions) == horizon and stripe]
        best = None
        anchor_indices = ([i for i, (_, node) in enumerate(phases)
                           if tuple(node.actions) == tuple(actions[-horizon:])]
                          if use_recorded_cycle_path else [])
        if use_recorded_cycle_path and not anchor_indices:
            continue
        first_indices = anchor_indices if use_recorded_cycle_path else range(len(phases))
        for i in first_indices:
            p1 = phases[i][0]
            for j in range(len(phases)):
                if i == j or (not use_recorded_cycle_path and j <= i):
                    continue
                p2 = phases[j][0]
                gap = min(abs(p1 - p2), 360 - abs(p1 - p2))
                if best is None or gap > best[0]:
                    best = (gap, i, j)
        if best is None or best[0] < 175:
            continue
        selected = [phases[best[1]], phases[best[2]]]
        exact_states = [replay(root, node.actions) for _, node in selected]
        exact_phases = [exact_phase(source) for source in exact_states]
        if exact_phases[0][1] != exact_phases[1][1]:
            raise ArithmeticError("local branches have different denominators")
        n = exact_phases[0][1]
        gap = abs(exact_phases[0][0] - exact_phases[1][0])
        separation = min(gap, 360 * n - gap)
        if separation < 170 * n:
            raise ArithmeticError("local phase pair failed exact separation")
        branches = []
        for (_, node), source in zip(selected, exact_states):
            winners, stripe, radius = safe_center_actions(source)
            if not stripe:
                raise ArithmeticError("local branch misses exact stripe")
            branches.append(dict(fork_actions=list(node.actions),
                                 source_approx=fast_pair(source),
                                 center_safe_first_actions=winners,
                                 three_branch_box_radius=(
                                     f"1/{radius}" if radius is not None
                                     else None)))
        if not any(branch["center_safe_first_actions"] for branch in branches):
            raise ArithmeticError("local pair has no center survivor")
        result.update(status="exact_local_phase_fork_found",
                      recorded_cycle_path_in_pair=use_recorded_cycle_path,
                      common_reached_root_frame=root.frame,
                      common_reached_root_approx=fast_pair(root),
                      fork_steps=horizon,
                      proposed_stripe_branches=len(phases),
                      exact_separation_floor_millidegrees=int(
                          1000 * separation // n),
                      exact_separation_at_least_170_degrees=True,
                      branch_count=2, branches=branches)
        return result
    result.update(status="no_short_phase_fork_found",
                  max_fork_steps=max_fork_steps)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--max-fork-steps", type=int, default=8)
    parser.add_argument("--use-recorded-cycle-path", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = search(args.candidate, args.max_fork_steps,
                    args.use_recorded_cycle_path)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "branches"}, indent=2))


if __name__ == "__main__":
    main()
