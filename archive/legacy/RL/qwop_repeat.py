"""Frame-preserving action repetition without advancing autoreset episodes."""
from dataclasses import replace
import torch


class RepeatQWOPEnv:
    def __init__(self, env, config):
        self.env, self.config = env, config

    def __getattr__(self, name):
        return getattr(self.env,name)

    def reset(self):
        return self.env.reset()

    def step(self, actions):
        first = self.env.step(actions)
        active = ~(first.terminated | first.truncated)
        # A world ending on the first frame retains its reset observation and
        # terminal metrics; it must not consume a frame of the next episode.
        second = self.env.step(actions,active_mask=active)
        reward = first.rewards + self.config.qwop_repeat_discount * torch.where(
            active,second.rewards,torch.zeros_like(second.rewards))
        crossing = torch.where(first.episode_distance >= 100,first.episode_frames,
            torch.where(active & (second.episode_distance >= 100),second.episode_frames,
                        torch.full_like(first.episode_frames,-1)))
        return replace(second,rewards=reward,
                       transition_frames=1+active.long(),first_100m_frame=crossing)

    def close(self):
        self.env.close()
