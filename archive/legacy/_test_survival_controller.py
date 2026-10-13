import contextlib
import io
import time
from collections import deque

import numpy as np

from controller import estimate_distance, scheduled_gains
from env import BirdEnv


env = BirdEnv()
env.reset()
x, y = env.state.last_position
previous_y = y
filtered_vy = 0.0
position_history = deque([(time.perf_counter(), x)], maxlen=12)
done = False
rows = []
started = time.perf_counter()

while not done and len(rows) < 30000:
    distance = estimate_distance(time.perf_counter() - started)
    kp, kd, sensitivity = scheduled_gains(distance, 6.0, 6.0, 1.5, 2.0)
    now = time.perf_counter()
    position_history.append((now, x))
    old_time, old_x = position_history[0]
    for candidate_time, candidate_x in position_history:
        if now - candidate_time <= 0.055:
            old_time, old_x = candidate_time, candidate_x
            break
    sample_span = max(now - old_time, 1.0 / 60.0)
    vx = (x - old_x) * ((1.0 / 60.0) / sample_span)
    measured_vy = y - previous_y
    filtered_vy = 0.65 * measured_vy + 0.35 * filtered_vy

    control = kp * (env.center - x) - kd * vx
    action = float(np.clip(control, -1.0, 1.0))

    prediction_horizon = 1.5 + 0.15 * np.sqrt(sensitivity)
    predicted_y = y + prediction_horizon * max(filtered_vy, 0.0)
    fall_risk = float(np.clip((predicted_y - 0.14) / 0.35, 0.0, 1.0))
    rescued = fall_risk > 0.0 and abs(control) >= 0.03
    if rescued:
        action = float(np.clip(control * (1.0 + 0.8 * fall_risk), -1.0, 1.0))

    previous_y = y
    with contextlib.redirect_stdout(io.StringIO()):
        _, reward, done, _ = env.step(np.array([action], dtype=np.float32))
    x, y = env.state.last_position
    rows.append((x, y, vx, filtered_vy, action, reward, distance, float(rescued)))

    if len(rows) % 1000 == 0 or done:
        block = np.asarray(rows[-1000:])
        print(
            "steps=", len(rows),
            "done=", done,
            "elapsed=", round(time.perf_counter() - started, 1),
            "distance_est=", round(distance, 1),
            "reward_mean=", round(float(np.mean(block[:, 5])), 3),
            "y_mean=", round(float(np.mean(block[:, 1])), 3),
            "y_max=", round(float(np.max(block[:, 1])), 3),
            "active_ratio=", round(float(np.mean(np.abs(block[:, 4]) >= 0.3)), 3),
            "rescue_ratio=", round(float(np.mean(block[:, 7])), 3),
            flush=True,
        )

print(
    "FINAL",
    "steps=", len(rows),
    "done=", done,
    "elapsed=", round(time.perf_counter() - started, 1),
    "distance_est=", round(distance, 1),
)
if done:
    print("FINAL_TRACE x y vx vy action reward distance rescued")
    for row in rows[-30:]:
        print(" ".join(f"{value:.5f}" for value in row))
env.close()
