"""Exact conditional center-cover lemma for every cycle in 79,167 classes.

The source is any safe pair whose zero-action penultimate angle lies in the
trimmed safe interval.  This module does not assert source reachability.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction as F
from pathlib import Path


D = 150000
SAFE_LO, SAFE_HI = F(-110), F(80)
GOOD_LO, GOOD_HI = 35415, 114581


def wrap(angle: F) -> F:
    return angle - 360 * ((angle + 180) // 360)


def update(pair: tuple[F, F], frame: int, action: int) -> tuple[F, F]:
    if action not in (-1, 0, 1):
        raise ValueError("action must be -1, 0, or 1")
    x, y = pair
    q = F(500 + frame, 500)
    return y, wrap((2 + q / 300) * y - x + action * q)


def safe(pair: tuple[F, F]) -> bool:
    return all(SAFE_LO <= angle <= SAFE_HI for angle in pair)


def pulse_differences(k: int, horizon: int) -> tuple[F, ...]:
    """Differences for a first-step ±1 pulse against a zero-action path.

    Valid as actual trajectory differences while all earlier perturbed
    outputs lie in the canonical safe interval.
    """
    if type(k) is not int or k < 1 or type(horizon) is not int or horizon < 2:
        raise ValueError("positive cycle and horizon at least two required")
    differences = [F(0), F(-(horizon - 1), 500)]
    for j in range(2, horizon + 1):
        q = F(360 * k) - F(horizon - j, 500)
        differences.append((2 + q / 300) * differences[-1] - differences[-2])
    return tuple(differences)


def universal_circle_cover(delta: F) -> bool:
    """Whether every circle translate of the 190-degree arc hits 0,±delta."""
    s = delta % 360
    return F(85) <= s <= F(275)


def dead_phase_width(delta: F) -> F:
    """Length of center-phase values missed by all three pulse actions."""
    points = sorted((F(0), delta % 360, (-delta) % 360))
    gaps = (points[1] - points[0], points[2] - points[1],
            360 - points[2] + points[0])
    return max(F(0), max(gaps) - 190)


def bad_class_phase_windows(delta: F) -> dict[str, F]:
    """Exact dead and three-way-winning phase windows for a bad class.

    Centers are modulo 360. Each open dead interval has the given width;
    each closed three-way winning interval has the given width. The two
    centers are antipodal, and the winning interval is 20 degrees wider.
    """
    points = sorted((F(0), delta % 360, (-delta) % 360))
    gaps = [points[1] - points[0], points[2] - points[1],
            360 - points[2] + points[0]]
    largest = max(gaps)
    if largest <= 190:
        raise ValueError("no dead phase in a good class")
    gap_index = gaps.index(largest)
    occupied_length = 360 - largest
    occupied_start = points[(gap_index + 1) % 3]
    occupied_center = occupied_start + occupied_length / 2
    triple_center = (F(-15) - occupied_center) % 360
    dead_center = (F(165) - occupied_center) % 360
    assert (dead_center - triple_center) % 360 == 180
    return dict(dead_center=dead_center,
                dead_width=largest - 190,
                triple_center=triple_center,
                triple_width=largest - 170)


def separated_phase_pair_guarantees_survival(
    delta: F, first_phase: F, second_phase: F
) -> bool:
    """Sufficient all-k phase-pair criterion inside the trimmed stripe.

    A bad class has only one dead phase arc, strictly shorter than 170
    degrees. Two phases with circular distance at least 170 cannot both
    occupy it. In a good class every phase already has a winner.
    """
    if universal_circle_cover(delta):
        return True
    distance = abs((first_phase - second_phase) % 360)
    return min(distance, 360 - distance) >= 170


def bad_class_source(k: int) -> tuple[F, F]:
    """For every bad class, build a safe source defeating all 2-step pulses.

    The source is a freely chosen state, with no original-start
    reachability claim.  The second action at the center has no effect
    modulo 360, so all nine two-step words fail on their second update.
    """
    delta = pulse_differences(k, 2)[-1]
    if universal_circle_cover(delta):
        raise ValueError("cycle is in a good class")
    windows = bad_class_phase_windows(delta)
    assert windows["dead_width"] == dead_phase_width(delta) > 0
    points = sorted((F(0), delta % 360, (-delta) % 360))
    gaps = [points[1] - points[0], points[2] - points[1],
            360 - points[2] + points[0]]
    gap_index = max(range(3), key=lambda index: gaps[index])
    largest_gap = gaps[gap_index]
    assert largest_gap > 190
    covered_arc = 360 - largest_gap
    arc_start = points[(gap_index + 1) % 3]
    # Shift the shortest arc containing the three offsets strictly inside
    # the unsafe circle arc (80,250), of length 170 degrees.
    target = 80 + (170 - covered_arc) / 2 - arc_start
    coefficient = 2 + F(6 * k, 5)
    lower_m = (F(-79) * coefficient - target) / 360
    m = -((-lower_m) // 1)  # exact ceiling
    first_zero_angle = (target + 360 * m) / coefficient
    assert F(-79) <= first_zero_angle < F(-79) + 360 / coefficient < 79
    source = (-first_zero_angle, F(0))
    assert safe(source)
    first_frame = 180000 * k - 501
    for first_action in (-1, 0, 1):
        first_state = update(source, first_frame, first_action)
        assert safe(first_state)
        for center_action in (-1, 0, 1):
            assert not safe(update(first_state, first_frame + 1,
                                   center_action))
    return source


def pulse_stripe_winner(
    source: tuple[F, F], k: int, horizon: int
) -> tuple[int, tuple[F, F]] | None:
    """Construct a safe action word under the lemma's exact hypotheses.

    The nominal path must be safe with the stated margins through h-1.
    The function returns None when hypotheses fail; this says nothing about
    other possible safe action words.
    """
    if not safe(source):
        return None
    differences = pulse_differences(k, horizon)
    if not universal_circle_cover(differences[-1]):
        return None
    first_frame = 180000 * k - 500 - horizon + 1
    nominal = source
    for j in range(1, horizon):
        nominal = update(nominal, first_frame + j - 1, 0)
        margin = abs(differences[j])
        if not SAFE_LO + margin <= nominal[1] <= SAFE_HI - margin:
            return None
    for first_action in (-1, 0, 1):
        state = source
        for j in range(1, horizon + 1):
            state = update(state, first_frame + j - 1,
                           first_action if j == 1 else 0)
            if not safe(state):
                break
        else:
            return first_action, state
    raise AssertionError("exact circle cover predicted no safe pulse")


def verify_two_step_all_k() -> dict:
    """Check rational endpoint arithmetic behind the symbolic all-k proof."""
    # At q=360k-1/500, the three first outputs differ by ±1/500.
    # The center coefficient is 2+6k/5; hence d2=-(6k+10)/2500.
    d2 = lambda k: -F(6 * k + 10, 2500)
    assert d2(1 + D) - d2(1) == -360
    assert -d2(GOOD_LO) == 85
    assert -d2(GOOD_HI) < 275 <= -d2(GOOD_HI + 1)
    assert -d2(GOOD_LO - 1) < 85
    # Across r=1,...,D, -d2(r) crosses 360 between D-2 and D-1.
    # The small remaining tail cannot add another good class.
    assert 360 < -d2(D) < 445
    assert -d2(D - 2) < 360 < -d2(D - 1)
    for r in (1, GOOD_LO - 1, GOOD_LO, GOOD_HI, GOOD_HI + 1, D):
        assert universal_circle_cover(d2(r)) == (GOOD_LO <= r <= GOOD_HI)
    return {
        "kind": "exact_two_step_center_pulse_cover_v1",
        "all_cycle_indices_in_residue_classes_proven": True,
        "cycle_period": D,
        "good_residue_interval_inclusive": [GOOD_LO, GOOD_HI],
        "good_residue_class_count": GOOD_HI - GOOD_LO + 1,
        "bad_residue_class_count": D - (GOOD_HI - GOOD_LO + 1),
        "source_condition": (
            "source pair safe; zero-action first output z in "
            "[-110+1/500,80-1/500]"
        ),
        "conclusion": (
            "one of first actions -1,0,1 followed by center action 0 "
            "survives both updates"
        ),
        "bad_class_counterexample": (
            "every bad class admits a safe source in the same trimmed stripe "
            "whose all nine two-update action words fail"
        ),
        "bad_class_phase_duality": (
            "dead and three-way-winning phase windows have antipodal "
            "centers; the latter is exactly 20 degrees wider and exceeds 20"
        ),
        "true_start_enters_source_stripe_proven": False,
        "full_cycle_transfer_proven": False,
        "all_future_induction_proven": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify_two_step_all_k()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
