"""Danmaku-RL MLP with environment-specific input and action dimensions."""


import torch
from torch import nn




from models.interfaces import QNetwork

class MLP(QNetwork):
    def __init__(self, hidden_size=256, layer_norm=True, observation_dim=3, action_dim=3,
                 output_transform=None, output_initialization=None):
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
        self.output_transform = output_transform
        if output_initialization is not None:output_initialization(self.final)

    def output_values(self, x, raw):
        return raw if self.output_transform is None else self.output_transform(x,raw)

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

def build_model(config):
    from models.registry import build_model as builder
    return builder(config)
