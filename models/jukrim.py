"""Jukrim actor-critic: the player attends over the arrows (Danmaku-RL's AttentionQNetwork trunk).

The observation is unchanged (games/jukrim/game.cjs): 6 player features (position, speed, elapsed
time, level), then 12 nearest arrows x (present, dx, dy, vx, vy, distance), then 2 more player
features (arrow count, distance from the centre). The MLP reads the arrows as one flat vector, so it
has to learn the same dodge for every slot; here one encoder is shared by all arrows and the player
embedding is the query of a multi-head cross-attention over them, so the result does not depend on
the arrows' order and absent slots are masked out.

Differences from Danmaku-RL's network (github.com/sangyeon-park/Danmaku-RL, model.py), all forced by
this observation: arrow positions are already relative to the player (its "absolute" position mode),
an arrow has 5 inputs (the distance too) and the player 8, and a value head sits next to the action
head for PPO.
"""
import torch
from torch import nn
from torch.distributions import Categorical

from models.interfaces import ActorCriticModel

LEAD_FEATURES = 6      # player x, y, vx, vy, elapsed, level
ARROW_SLOTS = 12
ARROW_FEATURES = 6     # present, dx, dy, vx, vy, distance
TAIL_FEATURES = 2      # arrow count, distance from the centre
PLAYER_FEATURES = LEAD_FEATURES + TAIL_FEATURES
OBSERVATION_DIM = LEAD_FEATURES + ARROW_SLOTS * ARROW_FEATURES + TAIL_FEATURES
NUM_HEADS = 4


class AttentionTrunk(nn.Module):
    def __init__(self, hidden_size, layer_norm):
        super().__init__()
        if hidden_size % NUM_HEADS:
            raise ValueError(f'hidden_size must be divisible by {NUM_HEADS} attention heads')
        self.hidden_size, self.head_dim = hidden_size, hidden_size // NUM_HEADS

        def norm():
            return nn.LayerNorm(hidden_size) if layer_norm else nn.Identity()

        self.player_encoder = nn.Sequential(nn.Linear(PLAYER_FEATURES, hidden_size), norm())
        # The present flag only masks; it is not an input.
        self.arrow_encoder = nn.Sequential(nn.Linear(ARROW_FEATURES - 1, hidden_size), norm())
        # A learned "no arrow" key/value that is never masked: with every slot empty the softmax
        # would otherwise be over nothing (NaN).
        self.empty_kv = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.q_linear = nn.Linear(hidden_size, hidden_size)
        self.k_linear = nn.Linear(hidden_size, hidden_size)
        self.v_linear = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.combine_norm = norm()
        self.relu = nn.ReLU()   # per-unit activations of the player embedding and the output

    def _heads(self, x):
        # (batch, items, hidden) -> (batch, heads, items, head_dim)
        return x.view(x.shape[0], x.shape[1], NUM_HEADS, self.head_dim).transpose(1, 2)

    def forward(self, x, with_representation=False, with_weights=False):
        x = x.float()
        batch = x.shape[0]
        arrows = x[:, LEAD_FEATURES:LEAD_FEATURES + ARROW_SLOTS * ARROW_FEATURES].reshape(batch, ARROW_SLOTS, ARROW_FEATURES)
        player = torch.cat([x[:, :LEAD_FEATURES], x[:, -TAIL_FEATURES:]], dim=1)
        player_embed = self.relu(self.player_encoder(player))                     # (batch, hidden)
        arrow_embed = torch.relu(self.arrow_encoder(arrows[..., 1:]))             # (batch, slots, hidden)
        kv = torch.cat([arrow_embed, self.empty_kv.expand(batch, 1, self.hidden_size)], dim=1)
        absent = torch.cat([arrows[..., 0] == 0, torch.zeros(batch, 1, dtype=torch.bool, device=x.device)], dim=1)
        q = self._heads(self.q_linear(player_embed).unsqueeze(1))                 # (batch, heads, 1, head_dim)
        k, v = self._heads(self.k_linear(kv)), self._heads(self.v_linear(kv))
        scores = q @ k.transpose(-2, -1) / self.head_dim ** 0.5                   # (batch, heads, 1, slots + 1)
        weights = torch.softmax(scores.masked_fill(absent[:, None, None, :], float('-inf')), dim=-1)
        attended = (weights @ v).transpose(1, 2).reshape(batch, self.hidden_size)
        representation = self.combine_norm(player_embed + self.out_proj(attended))
        features = self.relu(representation)
        if with_weights:
            return features, weights.squeeze(2)                                   # (batch, heads, slots + 1)
        return (features, representation) if with_representation else features


class JukrimAttentionActorCritic(ActorCriticModel):
    def __init__(self, hidden_size=256, layer_norm=False, observation_dim=OBSERVATION_DIM, action_dim=9):
        super().__init__()
        if observation_dim != OBSERVATION_DIM:
            raise ValueError(f'Jukrim attention expects {OBSERVATION_DIM} observation features, got {observation_dim}')
        self.hidden_size = hidden_size
        self.linear = AttentionTrunk(hidden_size, layer_norm)  # name kept for the shared-trunk diagnostics
        self.final = nn.Linear(hidden_size, action_dim)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward_features(self, x):
        return self.linear(x)

    def diagnostic_activations(self):
        return (self.linear.relu,)

    def forward(self, x):
        return self.final(self.forward_features(x))

    def attention_weights(self, x):
        """(batch, heads, 13): the weight on each arrow slot and, last, on the "no arrow" entry."""
        return self.linear(x, with_weights=True)[1]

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
