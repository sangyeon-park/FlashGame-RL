"""Run the model-derived survival controller on the unmodified game."""

from __future__ import annotations

import argparse

from survival_observer import HeadAngleLookup, ModelObserver
from survival_policy import BeamSearchPolicy, FractionalCancellationPolicy
from survival_session import StorkSession


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact-model Walk the Stork controller")
    parser.add_argument("--max-frames", type=int, default=18_000)
    parser.add_argument("--log-every", type=int, default=300)
    parser.add_argument("--policy", choices=("beam", "fractional"), default="beam")
    args = parser.parse_args()

    lookup = HeadAngleLookup.load()
    observer = ModelObserver.after_start_delay(lookup)
    policy = (
        BeamSearchPolicy(horizon=5, beam_width=24)
        if args.policy == "beam"
        else FractionalCancellationPolicy()
    )
    session = StorkSession()
    last_action = 0
    try:
        session.reset_and_start()
        for frame in range(1, args.max_frames + 1):
            action = policy.act(observer.state)
            session.set_action(action)
            session.wait_for_frame(frame)
            x, y, confidence = session.observe()
            estimated = observer.update(action, x, y, confidence)
            last_action = action

            if frame % args.log_every == 0 or confidence < 0.45:
                print(
                    f"frame={frame} seconds={frame / 30:.2f} action={action:+d} "
                    f"b={estimated.body_rotation:.2f} v={estimated.angular_velocity:.2f} "
                    f"scale={estimated.input_scale:.3f} x={x:.3f} y={y:.3f} "
                    f"confidence={confidence:.3f}",
                    flush=True,
                )
            if confidence < 0.45:
                print("terminated=screen_tracking_lost", flush=True)
                break
        else:
            print("terminated=max_frames", flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    main()
