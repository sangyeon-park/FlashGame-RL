import contextlib
import io
import time

import numpy as np

from env import BirdEnv


env = BirdEnv()
for action_value in (0.0, -0.35, 0.35):
    env.reset()
    rows = []
    done = False
    while not done and len(rows) < 200:
        started = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, done, _ = env.step(np.array([action_value], dtype=np.float32))
        x, y = env.state.last_position
        rows.append((x, y, env.state.temp_result_value, time.perf_counter() - started))

    print("action", action_value, "steps", len(rows))
    print("first", [tuple(round(v, 4) for v in row) for row in rows[:8]])
    print("last", [tuple(round(v, 4) for v in row) for row in rows[-8:]])
env.close()
