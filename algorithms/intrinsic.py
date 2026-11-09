"""Prediction-error exploration bonuses for PPO: RND and ICM.

Both score a transition (s, a, s') by how badly a network trained alongside the policy predicts
something about it, so states (or transitions) the agent has rarely seen pay more:

- RND (Burda et al. 2018, arXiv 1810.12894): a predictor learns to match a fixed random network's
  embedding of s'; the bonus is the squared error. It needs no action and no dynamics model.
- ICM (Pathak et al. 2017, arXiv 1705.05363): features phi are learned by an inverse dynamics model
  (phi(s), phi(s') -> a); a forward model predicts phi(s') from (phi(s), a), and the bonus is its
  squared error. The forward loss does not move phi, so the features keep only what the agent's
  actions change (as in the paper's inverse-dynamics features).
- ICM with LayerNorm ('icm_ln'): the same, with phi's output layer-normalized (no affine). Nothing in
  the inverse loss bounds phi's scale; without it the features grow, the forward model never catches
  up and the bonus stops fading in familiar places (fancypants_port_20261102.md 13.2).

Observations are normalized by running mean/std and clipped to +-5 before either network (RND paper).
The bonus is divided by a running standard deviation of the bonus itself and added to the game's
reward with a coefficient, so PPO keeps one reward stream and one value head; terminations and
truncations treat it like any other reward (episodic).
"""
import torch
from torch import nn
from torch.nn import functional as F

MODES = ('none', 'rnd', 'icm', 'icm_ln')


class RunningMeanStd:
    """Parallel (Chan et al.) running mean and variance over the leading batch dimension."""

    def __init__(self, shape, device):
        self.mean = torch.zeros(shape, device=device, dtype=torch.float64)
        self.var = torch.ones(shape, device=device, dtype=torch.float64)
        self.count = 1e-4

    def update(self, x):
        x = x.double()
        batch_mean, batch_var, n = x.mean(0), x.var(0, correction=0), x.shape[0]
        delta, total = batch_mean - self.mean, self.count + n
        self.mean = self.mean + delta * n / total
        self.var = (self.var * self.count + batch_var * n + delta.square() * self.count * n / total) / total
        self.count = total

    @property
    def std(self):
        return self.var.sqrt().float()


def encoder(config, output_dim):
    """Observation -> output_dim embedding: the policy's input encoder layout, separate weights."""
    if config.model == 'fancypants_cnn':
        from models.fancypants import FeatureEncoder
        return FeatureEncoder(output_dim)
    return nn.Sequential(nn.Linear(config.observation_dim, 256), nn.ReLU(),
                         nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, output_dim))


class RND(nn.Module):
    def __init__(self, config, embedding=128):
        super().__init__()
        self.target = encoder(config, embedding)
        self.target.requires_grad_(False)
        self.predictor = nn.Sequential(encoder(config, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                       nn.Linear(256, embedding))

    def errors(self, obs, actions, next_obs):
        return (self.predictor(next_obs) - self.target(next_obs)).square().mean(1)

    def loss(self, obs, actions, next_obs):
        error = self.errors(obs, actions, next_obs).mean()
        return error, dict(rnd_loss=error.detach())


class ICM(nn.Module):
    def __init__(self, config, features=128, beta=0.2, layer_norm=False):
        super().__init__()
        self.action_dim, self.beta = config.action_dim, beta
        self.phi = encoder(config, features)
        if layer_norm:
            self.phi = nn.Sequential(self.phi, nn.LayerNorm(features, elementwise_affine=False))
        self.inverse = nn.Sequential(nn.Linear(2 * features, 256), nn.ReLU(), nn.Linear(256, config.action_dim))
        self.forward_model = nn.Sequential(nn.Linear(features + config.action_dim, 256), nn.ReLU(),
                                           nn.Linear(256, features))

    def _forward_error(self, phi, next_phi, actions):
        prediction = self.forward_model(torch.cat([phi, F.one_hot(actions, self.action_dim).float()], 1))
        return .5 * (prediction - next_phi).square().sum(1)

    def errors(self, obs, actions, next_obs):
        return self._forward_error(self.phi(obs), self.phi(next_obs), actions)

    def loss(self, obs, actions, next_obs):
        phi, next_phi = self.phi(obs), self.phi(next_obs)
        inverse = F.cross_entropy(self.inverse(torch.cat([phi, next_phi], 1)), actions)
        forward = self._forward_error(phi.detach(), next_phi.detach(), actions).mean()
        return ((1 - self.beta) * inverse + self.beta * forward,
                dict(icm_inverse_loss=inverse.detach(), icm_forward_loss=forward.detach()))


class IntrinsicReward:
    """Owns the bonus network, its optimizer and the running normalizers."""

    def __init__(self, config, device):
        self.config, self.device = config, torch.device(device)
        self.module = (RND(config) if config.intrinsic == 'rnd' else
                       ICM(config, layer_norm=config.intrinsic == 'icm_ln')).to(self.device)
        self.optimizer = torch.optim.Adam([p for p in self.module.parameters() if p.requires_grad],
                                          lr=config.learning_rate)
        self.obs_stats = RunningMeanStd(config.observation_dim, self.device)
        self.bonus_stats = RunningMeanStd((), self.device)

    def normalize(self, obs):
        return ((obs - self.obs_stats.mean.float()) / (self.obs_stats.std + 1e-8)).clamp(-5, 5)

    @torch.no_grad()
    def rewards(self, obs, actions, next_obs):
        """Bonus per transition (flat batch); updates the normalizers with this rollout first."""
        self.obs_stats.update(next_obs)
        raw = self.module.errors(self.normalize(obs), actions, self.normalize(next_obs))
        self.bonus_stats.update(raw)
        scaled = raw / (self.bonus_stats.std + 1e-8)
        self.last_metrics = dict(intrinsic_raw_mean=raw.mean(), intrinsic_scaled_mean=scaled.mean(),
                                 intrinsic_scaled_max=scaled.max())
        return self.config.intrinsic_coef * scaled

    def update(self, obs, actions, next_obs):
        loss, metrics = self.module.loss(self.normalize(obs), actions, self.normalize(next_obs))
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return metrics
