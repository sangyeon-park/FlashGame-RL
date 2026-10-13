"""Check screen-derived angle against a known short action schedule."""

from __future__ import annotations

from survival_observer import HeadAngleLookup
from survival_model import StorkState, step
from survival_session import StorkSession


def main() -> None:
    lookup = HeadAngleLookup.load()
    state = StorkState()
    for _ in range(15):
        state = step(state, 0)
    schedule = [-1] * 10 + [1] * 12 + [-1] * 8
    session = StorkSession()
    try:
        session.reset_and_start()
        for frame, action in enumerate(schedule, start=1):
            session.set_action(action)
            session.wait_for_frame(frame)
            x, y, confidence = session.observe()
            state = step(state, action)
            if confidence < 0.5:
                print(f"frame={frame} invalid confidence={confidence:.3f}")
                break
            observed = lookup.estimate(x, y)
            print(
                f"frame={frame} model={state.body_rotation:.2f} "
                f"observed={observed:.2f} error={observed - state.body_rotation:.2f}",
                flush=True,
            )
    finally:
        session.close()


if __name__ == "__main__":
    main()
