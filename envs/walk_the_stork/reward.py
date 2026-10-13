"""EDIT HERE: one transition's learning reward; no reset/physics code.

alive_reward/death_reward values can also be overridden in the environment
config. This is the formula used by BOTH training and scalar evaluation.
"""

def frame_reward(terminated, config, *, state=None, actions=None, dtype=None):
    import torch
    # state is the NEXT physical (b,v,q) batch, before autoreset. actions is
    # the current integer action batch. They are available for custom shaping.
    alive, death = config.alive_reward, config.death_reward
    if dtype is not None:
        alive = torch.as_tensor(alive, dtype=dtype, device=terminated.device)
        death = torch.as_tensor(death, dtype=dtype, device=terminated.device)
    # === Survival reward; terminal death replaces the alive reward ===
    rewards = torch.where(terminated, death, alive)
    return rewards.float() if dtype is None else rewards
