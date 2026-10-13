"""Collect a short, reproducible visual trace alongside the exact model."""

from __future__ import annotations

import argparse

from survival_model import StorkState, step
from survival_policy import BeamSearchPolicy
from survival_session import StorkSession


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--policy", choices=("beam", "zero"), default="beam")
    args = parser.parse_args()

    session = StorkSession()
    policy = BeamSearchPolicy(horizon=5, beam_width=24)
    model_state = StorkState()
    for _ in range(15):
        model_state = step(model_state, 0)
    try:
        session.reset_and_start()
        for frame in range(1, args.frames + 1):
            action = policy.act(model_state) if args.policy == "beam" else 0
            session.set_action(action)
            session.wait_for_frame(frame)
            x, y, confidence = session.observe()
            model_state = step(model_state, action)
            print(
                f"{frame},{model_state.body_rotation:.6f},"
                f"{model_state.angular_velocity:.6f},{action},{x:.6f},{y:.6f},{confidence:.6f}",
                flush=True,
            )
            if confidence < 0.45:
                break
    finally:
        session.close()


if __name__ == "__main__":
    main()
