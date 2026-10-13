"""Independent exact verification of a reached short center-phase fork."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import gmpy2

from audit_reached_center_phase import action_slice
from certified_checkpoint_history_restart import terminal_pair_stream
from certified_history_residue_lift import D, replay_from_base
from exact_integer_walk import State
from unattended_survival_expansion import read_json, sha256_file
from verify_reached_center_phase_pair import center_phase_and_winners


def verify(candidate_path: Path) -> dict:
    candidate = read_json(candidate_path)
    if (candidate.get("kind") != "reached_local_center_phase_fork_v1"
            or candidate.get("status") != "exact_local_phase_fork_found"
            or len(candidate.get("branches", [])) != 2):
        raise ValueError("exact local fork candidate required")
    parent_path = Path(candidate["parent_candidate_path"])
    if sha256_file(parent_path) != candidate["parent_candidate_sha256"]:
        raise ValueError("parent candidate hash mismatch")
    parent = read_json(parent_path)
    recorded = candidate.get("anchor_kind") == "recorded_verified_cycle_path"
    if recorded:
        if not ((parent.get("kind") == "audited_reached_center_phase_v1"
                 and parent.get("exact_reached_source_and_center_replayed") is True)
                or parent.get("status") == "exact_phase_pair_found"):
            raise ValueError("recorded parent candidate invalid")
        winner = None
    else:
        if parent.get("status") != "exact_phase_pair_found":
            raise ValueError("parent phase-pair candidate invalid")
        winner = next((branch for branch in parent["branches"]
                       if branch["center_safe_first_actions"]), None)
        if winner is None:
            raise ValueError("parent lacks a surviving path")
    k = candidate["k"]
    manifest = read_json(candidate["verified_cycle_manifest"])
    if (manifest.get("kind") != "certified_finite_survival_cycle_v1"
            or manifest.get("status") != "verified"
            or manifest.get("verification", {}).get("ok") is not True
            or manifest.get("center_q") != 360 * k):
        raise ValueError("matching verified cycle manifest required")
    approach = next(step for step in manifest["steps"]
                    if step["stage"] == "approach")
    approach_path = Path(approach["path"])
    if (approach["sha256"] != candidate["approach_sha256"]
            or sha256_file(approach_path) != approach["sha256"]):
        raise ValueError("approach SHA-256 mismatch")
    pair, denominator = terminal_pair_stream(approach_path)
    pair = tuple(gmpy2.mpz(value) for value in pair)
    denominator = gmpy2.mpz(denominator)
    h = candidate["fork_steps"]
    source_frame = 180000 * k - 502
    root_frame = source_frame - h
    if recorded:
        bridge = next(step for step in manifest["steps"]
                      if step["stage"] == "center_bridge")
        bridge_path = Path(bridge["path"])
        if (candidate.get("recorded_center_bridge_sha256") != bridge["sha256"]
                or sha256_file(bridge_path) != bridge["sha256"]):
            raise ValueError("recorded bridge SHA-256 mismatch")
        anchor_actions = action_slice(bridge_path, approach["horizon"],
                                      source_frame)
    else:
        anchor_actions = winner["actions"]
    if (candidate["source_frame"] != source_frame
            or candidate["common_reached_root_frame"] != root_frame
            or len(anchor_actions) != source_frame - approach["horizon"]):
        raise ValueError("fork frame or parent word mismatch")
    prefix = anchor_actions[:-h]
    root_pair, root_denominator = replay_from_base(
        approach["horizon"], pair, denominator, prefix)
    exact = []
    branch_margins = []
    words = set()
    for branch in candidate["branches"]:
        actions = branch["fork_actions"]
        if (len(actions) != h
                or any(type(a) is not int or a not in (-1, 0, 1)
                       for a in actions)):
            raise ValueError("invalid fork action word")
        words.add(tuple(actions))
        source_pair, n = replay_from_base(root_frame, root_pair,
                                          root_denominator, actions)
        phase, phase_denominator, stripe, winners = center_phase_and_winners(
            k, source_pair, n)
        if not stripe or winners != branch["center_safe_first_actions"]:
            raise ArithmeticError("fork outcome disagrees with integer replay")
        exact.append(dict(phase=phase, denominator=phase_denominator,
                          winners=winners,
                          actions_sha256=hashlib.sha256(
                              bytes(a + 1 for a in actions)).hexdigest()))
        state = State(root_frame, root_pair[0], root_pair[1], root_denominator)
        margins = []
        for action in actions:
            choice = state.next_for_action(action)
            if choice is None:
                raise ArithmeticError("verified fork has an unsafe step")
            margins.append(choice[2])
            state.advance(choice[1])
        nominal = state.next_for_action(0)
        if nominal is None:
            raise ArithmeticError("verified fork misses nominal first step")
        margins.append(nominal[2])
        branch_margins.append(margins)
    if len(words) != 2 or exact[0]["denominator"] != exact[1]["denominator"]:
        raise ArithmeticError("fork paths are not distinct comparable states")
    if recorded and (tuple(anchor_actions[-h:]) not in words
                     or not exact[next(i for i, branch in enumerate(candidate["branches"])
                                       if tuple(branch["fork_actions"])
                                       == tuple(anchor_actions[-h:]))]["winners"]):
        raise ArithmeticError("recorded surviving center path missing from fork")
    n = exact[0]["denominator"]
    gap = abs(exact[0]["phase"] - exact[1]["phase"])
    separation = min(gap, 360 * n - gap)
    if separation < 170 * n or not any(item["winners"] for item in exact):
        raise ArithmeticError("short fork does not guarantee center survival")
    # An exact square around the common reached root preserves both short
    # safe words, their trimmed penultimate outputs, and >=170 separation.
    # After j updates, the pair supnorm perturbation is bounded by
    # P_j/(D^j*R), P_j=product_{i<=j}(C_i+D).
    n0 = root_denominator
    root_margin = min(root_pair[0] + 110 * n0,
                      80 * n0 - root_pair[0],
                      root_pair[1] + 110 * n0,
                      80 * n0 - root_pair[1])
    if root_margin <= 0:
        raise ArithmeticError("reached fork root lies on a safety boundary")
    thresholds = [(2 * n0 + root_margin - 1) // root_margin]
    product = 1
    for elapsed in range(1, h + 3):
        coefficient = 2 * D + 500 + root_frame + elapsed
        product *= coefficient + D
        if elapsed <= h:
            margin = min(margins[elapsed - 1] for margins in branch_margins)
            if margin <= 0:
                raise ArithmeticError("fork branch lies on safety boundary")
            thresholds.append((2 * product * n0 + margin - 1) // margin)
        elif elapsed == h + 1:
            margin = min(margins[h] for margins in branch_margins)
            extra = 500 * margin - D ** elapsed * n0
            if extra <= 0:
                raise ArithmeticError("fork nominal stripe has no interior")
            thresholds.append((1000 * product * n0 + extra - 1) // extra)
        else:
            excess = separation - 170 * n
            if excess <= 0:
                raise ArithmeticError("phase separation has no interior")
            thresholds.append((4 * product * n0 + excess - 1) // excess)
    radius_denominator = 1 << max(thresholds).bit_length()
    if any(radius_denominator < threshold for threshold in thresholds):
        raise ArithmeticError("branch-box radius is not conservative")
    return dict(kind="verified_reached_local_center_phase_fork_v1",
                ok=True, k=k, root_frame=root_frame,
                source_frame=source_frame,
                fork_steps=h,
                approach_sha256=approach["sha256"],
                parent_candidate_sha256=candidate["parent_candidate_sha256"],
                exact_separation_floor_millidegrees=int(
                    1000 * separation // n),
                branch_winner_counts=[len(item["winners"]) for item in exact],
                fork_action_sha256=[item["actions_sha256"] for item in exact],
                true_start_reached_common_root=True,
                recorded_cycle_path_in_pair=recorded,
                local_two_path_survival_guarantee_proven=True,
                common_root_phase_pair_box_radius=f"1/{radius_denominator}",
                all_states_in_root_box_generate_safe_separated_pair=True,
                all_future_induction_proven=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.candidate)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
