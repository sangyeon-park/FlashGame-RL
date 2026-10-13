"""Generate labeled head-position samples from two controlled fall traces."""

from __future__ import annotations

import csv
from pathlib import Path

from survival_model import StorkState, step
from survival_session import StorkSession


OUTPUT = Path("measurements/angle_calibration.csv")


def initial_state_after_start_delay() -> StorkState:
    state = StorkState()
    for _ in range(15):
        state = step(state, 0)
    return state


def collect(action: int, writer: csv.DictWriter[str]) -> None:
    session = StorkSession()
    state = initial_state_after_start_delay()
    try:
        session.reset_and_start()
        for frame in range(1, 80):
            session.set_action(action)
            session.wait_for_frame(frame)
            x, y, confidence = session.observe()
            state = step(state, action)
            if confidence < 0.5:
                break
            writer.writerow(
                {
                    "action": action,
                    "frame": frame,
                    "rotation": f"{state.body_rotation:.8f}",
                    "x": f"{x:.8f}",
                    "y": f"{y:.8f}",
                    "confidence": f"{confidence:.8f}",
                }
            )
            print(
                f"action={action:+d} frame={frame} b={state.body_rotation:.2f} "
                f"x={x:.3f} y={y:.3f}",
                flush=True,
            )
    finally:
        session.close()


def main() -> None:
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=("action", "frame", "rotation", "x", "y", "confidence")
        )
        writer.writeheader()
        collect(-1, writer)
        collect(1, writer)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
