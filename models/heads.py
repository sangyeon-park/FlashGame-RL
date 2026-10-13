"""PQN shared ReLU trunk with policy/value heads; legacy CleanRL model loading."""


import math

import torch
from torch import nn
from torch.distributions import Categorical

from models.mlp import MLP


from models.interfaces import ActorCriticModel

class ActorCritic(MLP, ActorCriticModel):
    """Reuse PQN's trunk, actor head and PyTorch initialization verbatim.

    Only the scalar value head is added. Inherited forward_features and
    forward expose the shared hidden activations and policy logits respectively.
    """

    def __init__(self, hidden_size=256, layer_norm=False, observation_dim=3, action_dim=3):
        super().__init__(hidden_size, layer_norm, observation_dim, action_dim)
        self.hidden_size = hidden_size
        self.value_head = nn.Linear(hidden_size, 1)

    def get_value(self, x):
        return self.value_head(self.forward_features(x))

    def get_action_and_value(self, x, action=None):
        features = self.forward_features(x)
        distribution = Categorical(logits=self.final(features))
        action = distribution.sample() if action is None else action
        return (action, distribution.log_prob(action), distribution.entropy(),
                self.value_head(features))

    def get_action_value_and_representations(self, x, action):
        # One signed representation and one SIGReg term for the shared trunk.
        representation = x.float()
        for layer in list(self.linear.children())[:-1]:
            representation = layer(representation)
        features = self.linear[-1](representation)
        distribution = Categorical(logits=self.final(features))
        return (distribution.log_prob(action), distribution.entropy(),
                self.value_head(features), [representation])


def layer_init(layer, std=math.sqrt(2), bias_const=0.):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class SeparateActorCritic(ActorCriticModel):
    """Read-only compatibility with PPO checkpoints predating the shared trunk."""
    def __init__(self, hidden_size=64, layer_norm=False):
        super().__init__()
        self.hidden_size = hidden_size

        def network(output_size, output_gain):
            if layer_norm:
                return nn.Sequential(layer_init(nn.Linear(3, hidden_size)),
                    nn.LayerNorm(hidden_size), nn.Tanh(),
                    layer_init(nn.Linear(hidden_size, hidden_size)),
                    nn.LayerNorm(hidden_size), nn.Tanh(),
                    layer_init(nn.Linear(hidden_size, output_size), output_gain))
            return nn.Sequential(layer_init(nn.Linear(3, hidden_size)), nn.Tanh(),
                layer_init(nn.Linear(hidden_size, hidden_size)), nn.Tanh(),
                layer_init(nn.Linear(hidden_size, output_size), output_gain))

        # Keep construction order identical to CleanRL for seeded comparisons.
        self.critic = network(1, 1.)
        self.actor = network(3, .01)

    def forward(self, x):
        """Policy logits; argmax is the deterministic evaluation/playback action."""
        return self.actor(x.float())

    def get_value(self, x):
        return self.critic(x.float())

    def get_action_and_value(self, x, action=None):
        distribution = Categorical(logits=self(x))
        action = distribution.sample() if action is None else action
        return action, distribution.log_prob(action), distribution.entropy(), self.get_value(x)

    def forward_features(self, x, branch="actor"):
        hidden = x.float()
        for layer in list(getattr(self, branch).children())[:-1]:
            hidden = layer(hidden)
        return hidden

    def get_action_value_and_representations(self, x, action):
        representations, outputs = [], []
        for network in (self.actor, self.critic):
            hidden = x.float()
            for layer in list(network.children())[:-2]:
                hidden = layer(hidden)
            representations.append(hidden)
            outputs.append(network[-1](network[-2](hidden)))
        distribution = Categorical(logits=outputs[0])
        return distribution.log_prob(action), distribution.entropy(), outputs[1], representations
