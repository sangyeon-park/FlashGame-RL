"""Danmaku-RL MLP with environment-specific input and action dimensions."""

import torch
from torch import nn


def build_model(config):
    """Load both algorithm checkpoints; old checkpoints default to PQN."""
    if config.get('algorithm') in ('flashsac_discrete','fasttd3_keys'):
        from .fast_offpolicy import FastConfig, build_fast_actor
        return build_fast_actor(FastConfig(**config))
    if config.get('algorithm')=='sac':
        from .sac import SACActor
        return SACActor(config['hidden_size'],config.get('observation_dim',288),config.get('action_dim',16),config.get('actor_output_gain',1.))
    if config.get("algorithm", "pqn") == "ppo":
        from .ppo_model import ActorCritic, SeparateActorCritic
        architecture = config.get("network_architecture", "separate")
        if architecture not in ("shared", "separate"):
            raise ValueError(f"Unknown PPO network architecture: {architecture}")
        model = ActorCritic if architecture == "shared" else SeparateActorCritic
        if architecture == "separate":
            return model(config["hidden_size"], config["layer_norm"])
        return model(config["hidden_size"], config["layer_norm"],
                     config.get("observation_dim", 3), config.get("action_dim", 3))
    return MLP(config["hidden_size"], config["layer_norm"],
               config.get("observation_dim", 3), config.get("action_dim", 3),
               config.get('qwop_completion_q_bounds',False),
               config.get('qwop_curriculum_q_bounds',False))


class MLP(nn.Module):
    def __init__(self, hidden_size=256, layer_norm=True, observation_dim=3, action_dim=3,
                 qwop_completion_q_bounds=False,qwop_curriculum_q_bounds=False):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(observation_dim, hidden_size),
            nn.LayerNorm(hidden_size) if layer_norm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size) if layer_norm else nn.Identity(),
            nn.ReLU(),
        )
        self.final = nn.Linear(hidden_size, action_dim)
        self.qwop_completion_q_bounds = qwop_completion_q_bounds
        self.qwop_curriculum_q_bounds = qwop_curriculum_q_bounds
        if qwop_curriculum_q_bounds:
            nn.init.constant_(self.final.bias,-.4054651081)
            with torch.no_grad():self.final.weight.mul_(.01)
        if qwop_completion_q_bounds:
            # Start close to the known all-failure return, not at optimistic Q.
            nn.init.constant_(self.final.bias,-4.)

    def output_values(self, x, raw):
        if not self.qwop_completion_q_bounds and not self.qwop_curriculum_q_bounds:
            return raw
        # obs[0]=torso_distance/100, obs[287]=elapsed_frame/H.
        # With gamma=1, scale=1, terminal Phi=0, future base failure
        # return=-(H-t)/H; any success return <=1. Subtract current Phi.
        phi=x[:,0:1].clamp(0.,1.)
        remaining=1.-x[:,287:288].clamp(0.,1.)
        lower=-remaining-phi
        upper=1.-phi
        if self.qwop_curriculum_q_bounds:
            mix=x[:,288:289].clamp(0.,1.)
            lower=(1-mix)*(-100*phi-75*remaining-5)+mix*100*lower
            upper=(1-mix)*(100*(1-phi)+20)+mix*100*upper
        value=lower+(upper-lower)*raw.sigmoid()
        return torch.minimum(upper,torch.maximum(lower,value))

    def forward_features(self, x):
        return self.linear(x.float())

    def forward(self, x):
        return self.output_values(x,self.final(self.forward_features(x)))

    def forward_with_representation(self, x):
        """Q values plus signed final hidden values for Gaussian regularization.

        Preserve the Q network and checkpoint keys. The official SIGReg trunk
        has no final activation; use our final pre-ReLU values so the target
        can contain negative values without changing the existing policy.
        """
        representation = x.float()
        for layer in list(self.linear.children())[:-1]:
            representation = layer(representation)
        features = self.linear[-1](representation)
        return self.output_values(x,self.final(features)), representation
