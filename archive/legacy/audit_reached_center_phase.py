"""Audit an original-start reached state two updates before a center.

Use a verified cycle manifest, stream the exact approach endpoint and the
short action suffix from its center-bridge certificate, and independently
replay only that suffix.  This is a finite reached-state observation, not
an all-cycle induction theorem.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gmpy2

from certified_checkpoint_history_restart import terminal_pair_stream
from certified_center_pulse_cover import (
    D, GOOD_HI, GOOD_LO, bad_class_phase_windows, pulse_differences,
)
from continue_exact_prefix import fast_pair
from exact_integer_walk import State
from unattended_survival_expansion import read_json, sha256_file


def action_slice(path: Path, start_frame: int, end_frame: int) -> list[int]:
    """Stream action indices start_frame+1,...,end_frame without JSON load."""
    if not 0 <= start_frame < end_frame:
        raise ValueError("invalid requested action slice")
    selected = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip() == '"actions": [':
                break
        else:
            raise ValueError("actions field missing")
        for frame, line in enumerate(stream, 1):
            value = line.strip()
            if value in ("]", "],"):
                raise ValueError("action certificate ends before requested frame")
            action = int(value.rstrip(","))
            if action not in (-1, 0, 1):
                raise ValueError("nonternary action in certificate")
            if frame > start_frame:
                selected.append(action)
            if frame == end_frame:
                break
    if len(selected) != end_frame - start_frame:
        raise ValueError("incomplete action slice")
    return selected


def safe_center_actions(source: State) -> tuple[list[int], bool, int | None]:
    """List viable penultimate actions and a certified three-branch box."""
    zero = source.next_for_action(0)
    stripe = (zero is not None
              and 500 * zero[2] >= D * source.denominator)
    winners = []
    first_margins = []
    center_margins = []
    for action in (-1, 0, 1):
        first = source.next_for_action(action)
        if first is None:
            continue
        first_margins.append(first[2])
        intermediate = State(source.frame, source.previous, source.current,
                             source.denominator)
        intermediate.advance(first[1])
        center_zero = intermediate.next_for_action(0)
        for center_action in (-1, 1):
            alternate = intermediate.next_for_action(center_action)
            if ((alternate is None) != (center_zero is None)
                    or (alternate is not None
                        and alternate[1] != center_zero[1])):
                raise ArithmeticError("center actions differ modulo 360")
        if center_zero is not None:
            winners.append(action)
            center_margins.append(center_zero[2])
    radius_denominator = None
    if len(winners) == 3:
        n = source.denominator
        source_margin = min(source.previous + 110 * n,
                            80 * n - source.previous,
                            source.current + 110 * n,
                            80 * n - source.current)
        if min(source_margin, *first_margins, *center_margins) > 0:
            c1 = 2 * D + 500 + source.frame + 1
            c2 = c1 + 1
            # The source supnorm perturbation grows by at most
            # L1=(c1+D)/D, then L2=(c2*(c1+D)+D^2)/D^2.
            thresholds = (
                (2 * n + source_margin - 1) // source_margin,
                (2 * (c1 + D) * n + min(first_margins) - 1)
                // min(first_margins),
                (2 * (c2 * (c1 + D) + D * D) * n
                 + min(center_margins) - 1) // min(center_margins),
            )
            radius_denominator = 1 << max(thresholds).bit_length()
    return winners, stripe, radius_denominator


def audit(manifest_path: Path) -> dict:
    manifest = read_json(manifest_path)
    if (manifest.get("kind") != "certified_finite_survival_cycle_v1"
            or manifest.get("status") != "verified"
            or manifest.get("verification", {}).get("ok") is not True):
        raise ValueError("verified whole-cycle manifest required")
    center_q = manifest["center_q"]
    if center_q % 360 or center_q < 360:
        raise ValueError("manifest center is not 360*k")
    k = center_q // 360
    center_frame = 180000 * k - 500
    approach = next(step for step in manifest["steps"]
                    if step["stage"] == "approach")
    bridge = next(step for step in manifest["steps"]
                  if step["stage"] == "center_bridge")
    approach_path = Path(approach["path"])
    bridge_path = Path(bridge["path"])
    for stage, path in ((approach, approach_path), (bridge, bridge_path)):
        if sha256_file(path) != stage["sha256"]:
            raise ValueError("cycle stage SHA-256 mismatch")
    if (not manifest["base_frame"] < approach["horizon"] < center_frame - 2
            or bridge["horizon"] < center_frame):
        raise ValueError("cycle stages do not straddle center")
    pair, denominator = terminal_pair_stream(approach_path)
    state = State(approach["horizon"], gmpy2.mpz(pair[0]),
                  gmpy2.mpz(pair[1]), gmpy2.mpz(denominator))
    actions = action_slice(bridge_path, state.frame, center_frame)
    source = None
    for action in actions:
        choice = state.next_for_action(action)
        if choice is None:
            raise ArithmeticError("recorded action suffix is unsafe")
        state.advance(choice[1])
        if state.frame == center_frame - 2:
            source = State(state.frame, state.previous, state.current,
                           state.denominator)
    if source is None or state.frame != center_frame:
        raise ArithmeticError("center replay missed expected frames")
    winners, stripe, radius_denominator = safe_center_actions(source)
    actual_first, actual_center = actions[-2:]
    if actual_first not in winners or actual_center not in (-1, 0, 1):
        raise ArithmeticError("recorded center continuation not among winners")
    windows = (bad_class_phase_windows(pulse_differences(k, 2)[-1])
               if not GOOD_LO <= k % 150000 <= GOOD_HI else None)
    return dict(kind="audited_reached_center_phase_v1", k=k,
                center_q=center_q, center_frame=center_frame,
                source_frame=source.frame,
                verified_cycle_manifest=str(Path(manifest_path).resolve()),
                approach_sha256=approach["sha256"],
                center_bridge_sha256=bridge["sha256"],
                replayed_actions_from_approach=len(actions),
                source_approx=fast_pair(source),
                source_in_two_step_pulse_stripe=stripe,
                two_step_safe_first_actions=winners,
                all_three_first_actions_robust_box_radius=(
                    f"1/{radius_denominator}"
                    if radius_denominator is not None else None),
                recorded_first_action=actual_first,
                recorded_center_action=actual_center,
                good_residue_class=GOOD_LO <= k % 150000 <= GOOD_HI,
                bad_class_phase_windows=(
                    {key: str(value) for key, value in windows.items()}
                    if windows is not None else None),
                exact_reached_source_and_center_replayed=True,
                all_future_induction_proven=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.manifest)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
