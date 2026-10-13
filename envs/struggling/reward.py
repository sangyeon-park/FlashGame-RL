"""EDIT HERE: survival/clear reward; coin score is a separate reporting metric."""

def frame_reward(dead, success, config, *, state=None, actions=None):
    import numpy as np
    # state is the simulator AFTER advance() (y/dy/mode/rope/level/etc.).
    # === Death -1, all other frames +0.01 by default; no clear bonus ===
    # success is available here if a new reward should include a clear bonus.
    return np.where(dead, config.death_reward, config.alive_reward).astype(np.float32)
