"""Batched original SWF arithmetic, independent of observation normalization.

Inputs are (body angle, unwrapped velocity, stored bi BEFORE its next increment).
No rendering, wall-clock gate, frame skipping, stochastic force, or action mask.
"""

from runtime.paths import PROJECT_ROOT, resource_path

import torch


def normalize_rotation(angle):
    angle = torch.fmod(angle, 360.0)
    return torch.where(angle < -180.0, angle + 360.0,
                       torch.where(angle > 180.0, angle - 360.0, angle))


def transition(state, actions):
    """One enterFrame; actions 0/1/2 encode original left/none/right.

Death tests the old angle. An integrated unsafe angle is still alive until
the following call, precisely as in the original SWF.
"""
    b, v, q = state.unbind(dim=-1)
    following_q = q + 0.002
    velocity = v + (actions.to(state.dtype) - 1.0) * following_q
    terminated = (b < -110.0) | (b > 80.0)
    outer = b / 3.0
    velocity = velocity + outer * following_q / 100.0
    rotation = normalize_rotation(b + velocity)
    rotation = torch.where(terminated, b, rotation)
    velocity = torch.where(terminated, torch.zeros_like(velocity), velocity)
    following = torch.stack((rotation, velocity, following_q), dim=-1)
    return following, terminated
