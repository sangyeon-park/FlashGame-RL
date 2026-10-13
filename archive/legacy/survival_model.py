"""Exact discrete-time physics extracted from emulator/bird.swf.

The game updates at 30 Hz. ``body_rotation`` and ``angular_velocity`` are the
SWF variables ``body._rotation`` and ``bs``.  Input is -1 (left), 0, or +1
(right).  This module does not interact with the game; it is a testable model
of its state transition.
"""

from __future__ import annotations

from dataclasses import dataclass


LEFT_FALL_DEGREES = -110.0
RIGHT_FALL_DEGREES = 80.0
FRAME_RATE = 30.0


@dataclass(frozen=True)
class StorkState:
    frame: int = 0
    body_rotation: float = 0.0
    angular_velocity: float = 1.0
    input_scale: float = 1.0
    alive: bool = True

    @property
    def elapsed_seconds(self) -> float:
        return self.frame / FRAME_RATE


def step(state: StorkState, action: int) -> StorkState:
    """Apply one original SWF enterFrame update without changing game rules."""
    if not state.alive:
        return state
    if action not in (-1, 0, 1):
        raise ValueError("action must be -1 (left), 0, or 1 (right)")

    scale = state.input_scale + 0.002
    velocity = state.angular_velocity + action * scale

    # In the original ActionScript the fall threshold is tested here, before
    # gravity and rotation are integrated for this frame.
    alive = LEFT_FALL_DEGREES <= state.body_rotation <= RIGHT_FALL_DEGREES
    if alive:
        # The ActionScript gravity term reads the stork clip's outer
        # ``_rotation``.  That value was set to ``body._rotation / 3`` in the
        # previous frame, so the effective coefficient is 1 / 300.
        velocity += state.body_rotation * scale / 300.0
        rotation = state.body_rotation + velocity
    else:
        rotation = state.body_rotation
        velocity = 0.0

    return StorkState(
        frame=state.frame + 1,
        body_rotation=rotation,
        angular_velocity=velocity,
        input_scale=scale,
        alive=alive,
    )
