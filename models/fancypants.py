"""Fancy Pants actor-critic: a small CNN over the terrain grid next to the vector features.

The observation is unchanged (games/fancypants/env_core.cjs): 182 vector features (global, Char,
baddies, movers) followed by the 3 x 15 x 21 terrain grid (ground, walls, platforms; 32 px cells
around Char). The MLP flattens the grid, so it has to learn each terrain shape at every cell; the
convolutions share one set of filters across the grid. The trunk after the encoders matches the MLP
(two hidden layers of hidden_size, ReLU, PyTorch default initialization).
"""
import torch
from torch import nn
from torch.distributions import Categorical

from models.interfaces import ActorCriticModel

VECTOR_FEATURES = 182
GRID_SHAPE = (3, 15, 21)
OBSERVATION_DIM = VECTOR_FEATURES + GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]


class GridEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(GRID_SHAPE[0], 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten())
        with torch.no_grad():
            self.output_dim = self.layers(torch.zeros(1, *GRID_SHAPE)).shape[1]

    def forward(self, grid):
        return self.layers(grid)


class Trunk(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.grid = GridEncoder()
        self.hidden = nn.Linear(VECTOR_FEATURES + self.grid.output_dim, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)
        self.relu = nn.ReLU()

    def forward(self, x, with_representation=False):
        x = x.float()
        grid = x[:, VECTOR_FEATURES:].reshape(-1, *GRID_SHAPE)
        h = self.relu(self.hidden(torch.cat([x[:, :VECTOR_FEATURES], self.grid(grid)], 1)))
        representation = self.output(h)
        features = self.relu(representation)
        return (features, representation) if with_representation else features


class FeatureEncoder(nn.Module):
    """Observation -> output_dim with the trunk's layout (grid CNN next to the vector features, one
    hidden layer); the exploration bonuses (algorithms/intrinsic.py) build their networks from it."""

    def __init__(self, output_dim, hidden_size=256):
        super().__init__()
        self.grid = GridEncoder()
        self.hidden = nn.Linear(VECTOR_FEATURES + self.grid.output_dim, hidden_size)
        self.output = nn.Linear(hidden_size, output_dim)

    def forward(self, x):
        x = x.float()
        grid = x[:, VECTOR_FEATURES:].reshape(-1, *GRID_SHAPE)
        return self.output(torch.relu(self.hidden(torch.cat([x[:, :VECTOR_FEATURES], self.grid(grid)], 1))))


class FancyCNNActorCritic(ActorCriticModel):
    def __init__(self, hidden_size=512, observation_dim=OBSERVATION_DIM, action_dim=18):
        super().__init__()
        if observation_dim != OBSERVATION_DIM:
            raise ValueError(f'Fancy Pants CNN expects {OBSERVATION_DIM} observation features, got {observation_dim}')
        self.hidden_size = hidden_size
        self.linear = Trunk(hidden_size)  # name kept for the shared-trunk diagnostics
        self.final = nn.Linear(hidden_size, action_dim)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward_features(self, x):
        return self.linear(x)

    def diagnostic_activations(self):
        # The two fully connected ReLU layers (one module, called twice); conv maps are not per-unit.
        return (self.linear.relu,)

    def forward(self, x):
        return self.final(self.forward_features(x))

    def get_value(self, x):
        return self.value_head(self.forward_features(x))

    def get_action_and_value(self, x, action=None):
        features = self.forward_features(x)
        distribution = Categorical(logits=self.final(features))
        action = distribution.sample() if action is None else action
        return action, distribution.log_prob(action), distribution.entropy(), self.value_head(features)

    def get_action_value_and_representations(self, x, action):
        features, representation = self.linear(x, with_representation=True)
        distribution = Categorical(logits=self.final(features))
        return (distribution.log_prob(action), distribution.entropy(),
                self.value_head(features), [representation])
