"""PQN rollout and Q(lambda) updates adapted from reference/agent.py.

Retains the reference's epsilon-greedy collection, pre-update value estimates,
Q(lambda) recursion, terminal/truncation handling, selectable optimizer, shuffled minibatches,
and repeated rollout epochs. There is no replay buffer or target network.
"""


import numpy as np
import torch
import torch.nn.functional as F

from configs.schema import PQNConfig
from models.mlp import MLP
from training.optimizers import create_optimizer
from training.regularization import SIGReg


from algorithms.interfaces import RolloutAlgorithm

class PQNAgent(RolloutAlgorithm):
    def __init__(self, config: PQNConfig, device, *, model=None):
        config.validate()
        self.config = config
        self.device = torch.device(device)
        from models.registry import build_model
        self.model = (model if model is not None else build_model(config.to_dict())).to(self.device)
        self.optimizer = create_optimizer(self.model.parameters(), config)
        self.sigreg = (SIGReg(config.hidden_size, config.sigreg_num_slices,
                             config.sigreg_num_t, config.sigreg_t_max).to(self.device)
                       if config.sigreg_lambda > 0 else None)
        self.last_learning_metrics = {}
        shape = (config.num_steps, config.num_envs)
        self.obs_buf = torch.zeros((*shape, config.observation_dim), device=self.device)
        self.actions_buf = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.rewards_buf = torch.zeros(shape, device=self.device)
        self.values_buf = torch.zeros(shape, device=self.device)
        self.terminated_buf = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.truncated_buf = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.trunc_bootstrap_values_buf = torch.zeros(shape, device=self.device)

    @torch.no_grad()
    def act(self, step, obs, epsilon):
        self.obs_buf[step].copy_(obs)
        values, greedy_actions = self.model(obs).max(dim=1)
        self.values_buf[step].copy_(values)
        explore = torch.rand(self.config.num_envs, device=self.device) < epsilon
        random_actions = torch.randint(
            0, self.config.action_dim, (self.config.num_envs,), device=self.device)
        actions = torch.where(explore, random_actions, greedy_actions)
        self.actions_buf[step].copy_(actions)
        return actions

    @torch.no_grad()
    def record_outcomes(self, step, reward, terminated, truncated, final_obs):
        self.rewards_buf[step].copy_(reward)
        self.terminated_buf[step].copy_(terminated)
        self.truncated_buf[step].copy_(truncated)
        if self.config.num_envs != len(reward):
            raise ValueError("outcome batch size mismatch")
        # Bootstrap values are read only at truncations; skip the extra network
        # pass without them. CUDA keeps it to avoid a per-frame synchronization.
        if final_obs is not None and (self.device.type != 'cpu' or self.truncated_buf[step].any()):
            bootstrap = self.model(final_obs).max(dim=1).values
            self.trunc_bootstrap_values_buf[step].copy_(bootstrap)

    @torch.no_grad()
    def compute_returns(self, next_obs):
        returns = torch.zeros_like(self.rewards_buf)
        next_value = self.model(next_obs).max(dim=1).values
        for t in reversed(range(self.config.num_steps)):
            if t == self.config.num_steps - 1:
                normal = self.rewards_buf[t] + self.config.gamma * next_value
            else:
                bootstrap = (self.config.q_lambda * returns[t + 1]
                    + (1.0 - self.config.q_lambda) * self.values_buf[t + 1])
                normal = self.rewards_buf[t] + self.config.gamma * bootstrap
            truncated = (self.rewards_buf[t] + self.config.gamma
                         * self.trunc_bootstrap_values_buf[t])
            target = torch.where(self.truncated_buf[t], truncated, normal)
            returns[t] = torch.where(
                self.terminated_buf[t], self.rewards_buf[t], target)
        return returns

    def learn(self, returns):
        config = self.config
        batch_obs = self.obs_buf.reshape(config.batch_size, config.observation_dim)
        batch_actions = self.actions_buf.reshape(config.batch_size, 1)
        batch_returns = returns.reshape(config.batch_size)
        minibatch_size = config.batch_size // config.num_minibatches
        indices = np.arange(config.batch_size)
        losses, values = [], []
        auxiliary_metrics = []
        for _ in range(config.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, config.batch_size, minibatch_size):
                # One index tensor per minibatch; a NumPy index is re-uploaded for every buffer it indexes.
                minibatch = torch.as_tensor(indices[start:start + minibatch_size], dtype=torch.long,
                                            device=batch_obs.device)
                if self.sigreg is None:
                    q_values = self.model(batch_obs[minibatch])
                else:
                    q_values, representation = self.model.forward_with_representation(
                        batch_obs[minibatch])
                predicted = q_values.gather(1, batch_actions[minibatch]).squeeze(1)
                target = batch_returns[minibatch]
                loss = (F.smooth_l1_loss(target, predicted)
                        if config.loss_fn == "huber"
                        else F.mse_loss(target, predicted))
                self.optimizer.zero_grad()
                total_loss = loss
                if self.sigreg is not None:
                    sigreg_loss, real_loss, imaginary_loss = self.sigreg(representation)
                    total_loss = loss + config.sigreg_lambda * sigreg_loss
                    auxiliary_metrics.append(torch.stack((sigreg_loss, real_loss,
                        imaginary_loss, total_loss)).detach())
                total_loss.backward()
                if config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), config.max_grad_norm)
                self.optimizer.step()
                # Transfer metrics once per rollout rather than once per minibatch.
                losses.append(loss.detach())
                values.append(predicted.detach().mean())
        loss, mean_q = torch.stack((
            torch.stack(losses).mean(), torch.stack(values).mean())).cpu().tolist()
        self.last_learning_metrics = dict(td_loss=loss, total_loss=loss)
        if auxiliary_metrics:
            sigreg_loss, real_loss, imaginary_loss, total_loss = torch.stack(
                auxiliary_metrics).mean(dim=0).cpu().tolist()
            self.last_learning_metrics.update(sigreg_loss=sigreg_loss,
                sigreg_real_loss=real_loss, sigreg_imaginary_loss=imaginary_loss,
                sigreg_weighted_loss=config.sigreg_lambda * sigreg_loss,
                total_loss=total_loss)
        return loss, mean_q

    def set_learning_rate(self, learning_rate):
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate


def linear_schedule(start, end, duration, t):
    return max((end - start) * t / max(duration, 1) + start, end)
