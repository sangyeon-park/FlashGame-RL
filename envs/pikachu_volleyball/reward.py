"""Sparse rally outcome; a finite-horizon failure is an absorbing loss."""
import numpy as np


def rewards(events, learner_sides):
    landed = np.array([e['landed'] for e in events], dtype=bool)
    timeout = np.array([e['timeout'] for e in events], dtype=bool)
    winners = np.array([e['winner'] for e in events])
    won = landed & (winners == learner_sides)
    reward = np.where(landed, np.where(won, 1., -1.), np.where(timeout, -1., 0.))
    return reward.astype(np.float32), landed | timeout, won, timeout
