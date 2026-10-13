"""Search two authentically reachable, separated precenter phases.

MPFR beam paths are proposals. Both chosen paths are independently replayed
from a verified original-start checkpoint using exact integer physics.
The result is a finite two-path witness, not a full-cycle induction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gmpy2

from audit_reached_center_phase import safe_center_actions
from certified_checkpoint_history_restart import terminal_pair_stream
from certified_center_pulse_cover import D
from continue_exact_prefix import fast_pair
from exact_integer_walk import State
from search_exact_collapse_continuation import beam_propose_mpfr
from unattended_survival_expansion import read_json, sha256_file


def approximate_phase(node, k: int) -> tuple[float, bool]:
    q1 = gmpy2.mpfr(360 * k) - gmpy2.mpfr(1) / 500
    c1 = 2 + q1 / 300
    raw1 = c1 * node.current - node.previous
    first = raw1 - 360 * gmpy2.floor((raw1 + 180) / 360)
    stripe = -110 + gmpy2.mpfr(1) / 500 <= first <= 80 - gmpy2.mpfr(1) / 500
    c2 = 2 + gmpy2.mpfr(6 * k) / 5
    raw_center = c2 * first - node.current
    phase = raw_center - 360 * gmpy2.floor(raw_center / 360)
    return float(phase), bool(stripe)


def exact_phase(state: State) -> tuple[int, int]:
    k, remainder = divmod(state.frame + 502, 180000)
    if k < 1 or remainder:
        raise ValueError("state is not two frames before a center")
    n = state.denominator
    q1 = 180000 * k - 1
    first_denominator = D * n
    raw1 = (2 * D + q1) * state.current - D * state.previous
    first = raw1 - 360 * first_denominator * (
        (raw1 + 180 * first_denominator) // (360 * first_denominator))
    if not (-110 * first_denominator + 300 * n <= first
            <= 80 * first_denominator - 300 * n):
        raise ValueError("candidate misses the trimmed first-step stripe")
    q2 = q1 + 1
    final_denominator = D * first_denominator
    raw_center = (2 * D + q2) * first - D * D * state.current
    return int(raw_center % (360 * final_denominator)), int(final_denominator)


def replay(base: State, actions) -> State:
    state = State(base.frame, base.previous, base.current, base.denominator)
    for action in actions:
        choice = state.next_for_action(action)
        if choice is None:
            raise ValueError("beam proposal failed exact safe replay")
        state.advance(choice[1])
    return state


def search(manifest_path: Path, width: int = 512,
           precision_digits: int = 900) -> dict:
    manifest = read_json(manifest_path)
    if (manifest.get("kind") != "certified_finite_survival_cycle_v1"
            or manifest.get("status") != "verified"
            or manifest.get("verification", {}).get("ok") is not True):
        raise ValueError("verified whole-cycle manifest required")
    k = manifest["center_q"] // 360
    if manifest["center_q"] != 360 * k or k < 1:
        raise ValueError("invalid center q")
    approach = next(step for step in manifest["steps"]
                    if step["stage"] == "approach")
    approach_path = Path(approach["path"])
    if sha256_file(approach_path) != approach["sha256"]:
        raise ValueError("approach SHA-256 mismatch")
    pair, denominator = terminal_pair_stream(approach_path)
    base = State(approach["horizon"], gmpy2.mpz(pair[0]),
                 gmpy2.mpz(pair[1]), gmpy2.mpz(denominator))
    source_frame = 180000 * k - 502
    if not 0 < source_frame - base.frame <= 1000:
        raise ValueError("approach must be within 1000 updates of source")
    nodes = beam_propose_mpfr(base, [[]], source_frame - base.frame,
                              precision_digits, "margin", width,
                              return_nodes=True, diversity_step=5)
    bits = int(precision_digits * 3.322) + 100
    with gmpy2.context(precision=bits):
        phases = [(phase, node) for node in nodes
                  for phase, stripe in [approximate_phase(node, k)]
                  if len(node.actions) == source_frame - base.frame
                  and stripe]
    best = None
    for i, (p1, _) in enumerate(phases):
        for j in range(i + 1, len(phases)):
            p2 = phases[j][0]
            separation = min(abs(p1 - p2), 360 - abs(p1 - p2))
            if best is None or separation > best[0]:
                best = (separation, i, j)
    result = dict(kind="reached_center_phase_pair_search_v1", k=k,
                  approach_frame=base.frame, source_frame=source_frame,
                  verified_cycle_manifest=str(Path(manifest_path).resolve()),
                  approach_sha256=approach["sha256"],
                  proposed_beam_nodes=len(nodes),
                  proposed_stripe_nodes=len(phases),
                  best_proposed_phase_separation=(best[0] if best else None),
                  all_future_induction_proven=False)
    if best is None or best[0] < 175:
        result["status"] = "no_wide_pair_proposed"
        return result
    selected = [phases[best[1]], phases[best[2]]]
    exact_states = [replay(base, node.actions) for _, node in selected]
    exact_phases = [exact_phase(state) for state in exact_states]
    if exact_phases[0][1] != exact_phases[1][1]:
        raise ArithmeticError("two branches have different exact denominators")
    denominator = exact_phases[0][1]
    difference = abs(exact_phases[0][0] - exact_phases[1][0])
    separation = min(difference, 360 * denominator - difference)
    if separation < 170 * denominator:
        raise ArithmeticError("proposed phase separation failed exact check")
    branches = []
    for (_, node), state, (phase, _) in zip(selected, exact_states, exact_phases):
        winners, stripe, radius = safe_center_actions(state)
        if not stripe:
            raise ArithmeticError("exact source misses proposed stripe")
        branches.append(dict(actions=list(node.actions),
                             source_approx=fast_pair(state),
                             center_phase_approx=float(
                                 (phase >> max(0, denominator.bit_length() - 70))
                                 / (denominator >> max(0, denominator.bit_length() - 70))),
                             center_safe_first_actions=winners,
                             three_branch_box_radius=(
                                 f"1/{radius}" if radius is not None else None)))
    if not any(branch["center_safe_first_actions"] for branch in branches):
        raise ArithmeticError("phase bracket did not yield a surviving branch")
    result.update(status="exact_phase_pair_found",
                  exact_circular_separation_at_least_170_degrees=True,
                  source_reachable_from_verified_approach=True,
                  branch_count=2, branches=branches)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--precision-digits", type=int, default=900)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = search(args.manifest, args.width, args.precision_digits)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "branches"}, indent=2))


if __name__ == "__main__":
    main()
