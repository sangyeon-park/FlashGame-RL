"""Recover the SWF body angle from the rendered head position."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from survival_model import StorkState, step


@dataclass
class HeadAngleLookup:
    samples: list[tuple[float, float, float]]

    @classmethod
    def load(cls, path: str | Path = "measurements/angle_calibration.csv") -> "HeadAngleLookup":
        with Path(path).open(newline="", encoding="utf-8") as file:
            rows = csv.DictReader(file)
            samples = [
                (float(row["x"]), float(row["y"]), float(row["rotation"]))
                for row in rows
                if float(row["confidence"]) >= 0.5
            ]
        if len(samples) < 8:
            raise RuntimeError("Angle calibration needs at least eight valid samples")
        return cls(samples)

    def estimate(self, x: float, y: float) -> float:
        # Y varies more than X near the ends, so normalize it to the same
        # useful range before nearest-neighbour interpolation.
        neighbours = sorted(
            self.samples,
            key=lambda item: (item[0] - x) ** 2 + ((item[1] - y) * 0.8) ** 2,
        )[:3]
        weighted_rotation = 0.0
        total_weight = 0.0
        for sample_x, sample_y, rotation in neighbours:
            distance_squared = (sample_x - x) ** 2 + ((sample_y - y) * 0.8) ** 2
            weight = 1.0 / max(distance_squared, 1e-6)
            weighted_rotation += weight * rotation
            total_weight += weight
        return weighted_rotation / total_weight


@dataclass
class ModelObserver:
    """Alpha-beta correction of the exact model with fresh screen measurements."""

    state: StorkState
    lookup: HeadAngleLookup
    last_position: tuple[float, float] | None = None

    @classmethod
    def after_start_delay(cls, lookup: HeadAngleLookup) -> "ModelObserver":
        state = StorkState()
        for _ in range(15):
            state = step(state, 0)
        return cls(state=state, lookup=lookup)

    def update(self, action: int, x: float, y: float, confidence: float) -> StorkState:
        predicted = step(self.state, action)
        if confidence >= 0.5:
            measured_rotation = self.lookup.estimate(x, y)
            fresh = self.last_position is None or max(
                abs(x - self.last_position[0]), abs(y - self.last_position[1])
            ) > 0.004
            if fresh:
                residual = max(-8.0, min(8.0, measured_rotation - predicted.body_rotation))
                self.state = StorkState(
                    frame=predicted.frame,
                    body_rotation=predicted.body_rotation + 0.65 * residual,
                    angular_velocity=predicted.angular_velocity + 0.12 * residual,
                    input_scale=predicted.input_scale,
                    alive=predicted.alive,
                )
            else:
                self.state = predicted
            self.last_position = (x, y)
        else:
            self.state = predicted
        return self.state
