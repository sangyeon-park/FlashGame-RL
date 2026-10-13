"""Controllers designed from the extracted Walk the Stork state equation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from survival_model import LEFT_FALL_DEGREES, RIGHT_FALL_DEGREES, StorkState


@dataclass
class FractionalCancellationPolicy:
    """Use pulse-density modulation to realize the required fractional input.

    The physics accepts only a held left/right key for one frame, while the
    exact cancelling input is usually fractional.  The accumulator converts
    that fractional value into sparse one-frame key presses without changing
    the intended long-run torque.
    """

    residual: float = 0.0

    def reset(self) -> None:
        self.residual = 0.0

    def act(self, state: StorkState) -> int:
        scale = state.input_scale + 0.002
        desired = -(
            (state.body_rotation + state.angular_velocity) / scale
            + state.body_rotation / 300.0
        )
        desired = max(-1.0, min(1.0, desired))
        self.residual += desired
        if self.residual >= 0.5:
            self.residual -= 1.0
            return 1
        if self.residual <= -0.5:
            self.residual += 1.0
            return -1
        return 0


@dataclass
class BeamSearchPolicy:
    """Finite-horizon controller over the exact discrete left/no/right model."""

    horizon: int = 10
    beam_width: int = 192
    target_rotation: float = -15.0

    def reset(self) -> None:
        pass

    def act(self, state: StorkState) -> int:
        # (rotation, velocity, first_action, smallest_future_margin)
        candidates = [(state.body_rotation, state.angular_velocity, 0, 1.0)]
        for depth in range(self.horizon):
            scale = state.input_scale + 0.002 * (depth + 1)
            expanded = []
            for rotation, velocity, first_action, margin in candidates:
                for action in (-1, 0, 1):
                    new_velocity = velocity + scale * (action + rotation / 300.0)
                    new_rotation = rotation + new_velocity
                    new_margin = min(
                        margin,
                        (new_rotation - LEFT_FALL_DEGREES)
                        / (RIGHT_FALL_DEGREES - LEFT_FALL_DEGREES),
                        (RIGHT_FALL_DEGREES - new_rotation)
                        / (RIGHT_FALL_DEGREES - LEFT_FALL_DEGREES),
                    )
                    if new_margin > 0.0:
                        expanded.append(
                            (
                                new_rotation,
                                new_velocity,
                                action if depth == 0 else first_action,
                                new_margin,
                            )
                        )
            if not expanded:
                return 0
            expanded.sort(
                key=lambda item: (
                    item[3],
                    -abs(item[0] - self.target_rotation),
                    -abs(item[1]) / scale,
                ),
                reverse=True,
            )
            candidates = expanded[: self.beam_width]

        return candidates[0][2]


@dataclass
class ExhaustiveMpcPolicy:
    """Search every three-action sequence in a short exact-model horizon."""

    horizon: int = 5
    target_rotation: float = -15.0

    def reset(self) -> None:
        pass

    def act(self, state: StorkState) -> int:
        best_action = 0
        best_score: tuple[float, float, float] | None = None
        for sequence in product((-1, 0, 1), repeat=self.horizon):
            rotation = state.body_rotation
            velocity = state.angular_velocity
            margin = 1.0
            for depth, action in enumerate(sequence, start=1):
                scale = state.input_scale + 0.002 * depth
                velocity += scale * (action + rotation / 300.0)
                rotation += velocity
                margin = min(
                    margin,
                    (rotation - LEFT_FALL_DEGREES)
                    / (RIGHT_FALL_DEGREES - LEFT_FALL_DEGREES),
                    (RIGHT_FALL_DEGREES - rotation)
                    / (RIGHT_FALL_DEGREES - LEFT_FALL_DEGREES),
                )
            if margin <= 0.0:
                continue
            score = (margin, -abs(rotation - self.target_rotation), -abs(velocity))
            if best_score is None or score > best_score:
                best_score = score
                best_action = sequence[0]
        return best_action


@dataclass
class OneStepMpcPolicy:
    """Choose the physically feasible next angle closest to the safe midpoint."""

    target_rotation: float = -15.0

    def reset(self) -> None:
        pass

    def act(self, state: StorkState) -> int:
        scale = state.input_scale + 0.002
        return min(
            (-1, 0, 1),
            key=lambda action: abs(
                state.body_rotation
                + state.angular_velocity
                + scale * (action + state.body_rotation / 300.0)
                - self.target_rotation
            ),
        )
