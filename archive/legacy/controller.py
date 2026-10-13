import argparse
import contextlib
import io
import time

import numpy as np

from env import BirdEnv


def estimate_distance(elapsed_seconds):
    """Estimate the displayed walking distance in meters from active game time."""
    return max(
        0.0,
        0.014625 * elapsed_seconds ** 2
        + 0.49071 * elapsed_seconds
        + 0.245,
    )


def estimate_sensitivity(distance):
    """Estimated dynamics sensitivity relative to the first 30 meters."""
    return max(1.0, 0.33 + 0.0246 * distance)


def scheduled_gains(distance, base_kp, base_kd, min_kp, min_kd):
    sensitivity = estimate_sensitivity(distance)
    kp = max(min_kp, base_kp / np.sqrt(sensitivity))
    kd = max(min_kd, base_kd / np.sqrt(sensitivity))
    return kp, kd, sensitivity


def run_controller(kp, kd, max_steps, adaptive, min_kp, min_kd):
    env = BirdEnv()
    x = float(env.reset()[0])
    previous_x = x
    total_reward = 0.0
    positions = []
    actions = []
    done = False
    started = time.perf_counter()

    try:
        while not done and (max_steps == 0 or len(positions) < max_steps):
            elapsed = time.perf_counter() - started
            distance = estimate_distance(elapsed)
            if adaptive:
                current_kp, current_kd, sensitivity = scheduled_gains(
                    distance, kp, kd, min_kp, min_kd
                )
            else:
                current_kp, current_kd, sensitivity = kp, kd, 1.0

            velocity = x - previous_x
            control = current_kp * (env.center - x) - current_kd * velocity
            action = float(np.clip(control, -1, 1))
            previous_x = x
            with contextlib.redirect_stdout(io.StringIO()):
                observation, reward, done, _ = env.step(
                    np.array([action], dtype=np.float32)
                )

            x = float(observation[0])
            total_reward += float(reward)
            positions.append(x)
            actions.append(action)
    finally:
        env.close()

    steps = len(positions)
    maximum_reward = steps * 4
    print(f"steps: {steps}")
    print(f"terminated: {done}")
    elapsed = time.perf_counter() - started
    distance = estimate_distance(elapsed)
    current_kp, current_kd, sensitivity = scheduled_gains(
        distance, kp, kd, min_kp, min_kd
    )
    print(f"elapsed seconds: {elapsed:.3f}")
    print(f"estimated distance: {distance:.1f} m")
    if adaptive:
        print(f"estimated sensitivity: {sensitivity:.2f}x")
        print(f"final gains: Kp={current_kp:.3f}, Kd={current_kd:.3f}")
    print(f"reward: {total_reward:.3f} / {maximum_reward}")
    if maximum_reward:
        print(f"reward efficiency: {total_reward / maximum_reward * 100:.3f}%")
        print(f"mean absolute center error: {np.mean(np.abs(np.array(positions) - env.center)):.5f}")
        print(f"mean absolute action: {np.mean(np.abs(actions)):.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PD controller for Walk the Stork")
    parser.add_argument("--kp", type=float, default=6.0)
    parser.add_argument("--kd", type=float, default=6.0)
    parser.add_argument("--min-kp", type=float, default=1.5)
    parser.add_argument("--min-kd", type=float, default=2.0)
    parser.add_argument(
        "--fixed-gains",
        action="store_true",
        help="Disable distance-based gain scheduling.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2000,
        help="Maximum control steps; use 0 to run until the stork falls.",
    )
    args = parser.parse_args()
    run_controller(
        args.kp,
        args.kd,
        args.max_steps,
        not args.fixed_gains,
        args.min_kp,
        args.min_kd,
    )
