"""Independent exact replay of two original-start center-phase branches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import gmpy2

from certified_checkpoint_history_restart import terminal_pair_stream
from certified_history_residue_lift import D, replay_from_base
from unattended_survival_expansion import read_json, sha256_file


def center_phase_and_winners(k, pair, n):
    x, y = pair
    q1 = 180000 * k - 1
    q2 = q1 + 1
    first_denominator = D * n
    center_denominator = D * first_denominator
    winners = []
    phase = None
    stripe = False
    for action in (-1, 0, 1):
        raw_first = ((2 * D + q1) * y - D * x
                     + action * 300 * q1 * n)
        first = raw_first - 360 * first_denominator * (
            (raw_first + 180 * first_denominator)
            // (360 * first_denominator))
        if action == 0:
            stripe = (-110 * first_denominator + 300 * n <= first
                      <= 80 * first_denominator - 300 * n)
            raw_center = (2 * D + q2) * first - D * D * y
            phase = raw_center % (360 * center_denominator)
        if not -110 * first_denominator <= first <= 80 * first_denominator:
            continue
        raw_center = (2 * D + q2) * first - D * D * y
        center = raw_center - 360 * center_denominator * (
            (raw_center + 180 * center_denominator)
            // (360 * center_denominator))
        if -110 * center_denominator <= center <= 80 * center_denominator:
            winners.append(action)
    return int(phase), int(center_denominator), stripe, winners


def verify(candidate_path: Path) -> dict:
    candidate = read_json(candidate_path)
    if (candidate.get("kind") != "reached_center_phase_pair_search_v1"
            or candidate.get("status") != "exact_phase_pair_found"
            or len(candidate.get("branches", [])) != 2):
        raise ValueError("two-branch candidate required")
    k = candidate["k"]
    manifest_path = Path(candidate["verified_cycle_manifest"])
    manifest = read_json(manifest_path)
    if (manifest.get("kind") != "certified_finite_survival_cycle_v1"
            or manifest.get("status") != "verified"
            or manifest.get("verification", {}).get("ok") is not True
            or manifest.get("center_q") != 360 * k):
        raise ValueError("matching verified cycle manifest required")
    approach = next(step for step in manifest["steps"]
                    if step["stage"] == "approach")
    approach_path = Path(approach["path"])
    if (approach["sha256"] != candidate["approach_sha256"]
            or sha256_file(approach_path) != approach["sha256"]
            or approach["horizon"] != candidate["approach_frame"]):
        raise ValueError("approach certificate or hash mismatch")
    base_pair, base_denominator = terminal_pair_stream(approach_path)
    base_pair = tuple(gmpy2.mpz(value) for value in base_pair)
    base_denominator = gmpy2.mpz(base_denominator)
    source_frame = 180000 * k - 502
    if candidate["source_frame"] != source_frame:
        raise ValueError("wrong source frame")
    exact = []
    for branch in candidate["branches"]:
        actions = branch["actions"]
        if (len(actions) != source_frame - approach["horizon"]
                or any(type(action) is not int or action not in (-1, 0, 1)
                       for action in actions)):
            raise ValueError("invalid action suffix")
        pair, denominator = replay_from_base(
            approach["horizon"], base_pair, base_denominator, actions)
        phase, phase_denominator, stripe, winners = center_phase_and_winners(
            k, pair, denominator)
        if not stripe or winners != branch["center_safe_first_actions"]:
            raise ArithmeticError("recorded stripe/winners disagree with replay")
        exact.append(dict(phase=phase, denominator=phase_denominator,
                          winners=winners,
                          actions_sha256=hashlib.sha256(
                              bytes(action + 1 for action in actions)).hexdigest()))
    if exact[0]["denominator"] != exact[1]["denominator"]:
        raise ArithmeticError("branch phase denominators differ")
    denominator = exact[0]["denominator"]
    gap = abs(exact[0]["phase"] - exact[1]["phase"])
    separation = min(gap, 360 * denominator - gap)
    if separation < 170 * denominator or not any(item["winners"] for item in exact):
        raise ArithmeticError("two paths fail the all-k phase-pair criterion")
    return dict(kind="verified_reached_center_phase_pair_v1",
                ok=True, k=k, source_frame=source_frame,
                approach_sha256=approach["sha256"],
                exact_circular_separation_floor_millidegrees=int(
                    1000 * separation // denominator),
                exact_circular_separation_at_least_170_degrees=True,
                branch_winner_counts=[len(item["winners"]) for item in exact],
                branch_action_sha256=[item["actions_sha256"] for item in exact],
                true_start_reached_both_sources=True,
                at_least_one_center_survivor_proven=True,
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
