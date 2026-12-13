"""Court-local PPO optimizers with the ordinary per-trajectory PPO GAE."""
import math

import numpy as np
import torch

from algorithms.ppo import PPOAgent, clipped_losses
from models.pikachu import PikachuIndependentCourts, PikachuSideHeads
from training.optimizers import create_optimizer


class CourtOptimizers:
    """Named checkpoint facade; all learning steps use a single court optimizer."""
    def __init__(self, models, config):
        self.by_side = {side: create_optimizer(model.parameters(), config)
                        for side, model in models.items()}

    @property
    def param_groups(self):
        return [group for optimizer in self.by_side.values() for group in optimizer.param_groups]

    def state_dict(self):
        return {side: optimizer.state_dict() for side, optimizer in self.by_side.items()}

    def load_state_dict(self, state):
        if set(state) != set(self.by_side):
            raise ValueError('Expected independent left and right optimizer states')
        for side, optimizer in self.by_side.items():
            optimizer.load_state_dict(state[side])


class IndependentCourtPPOAgent(PPOAgent):
    def __init__(self, config, device, *, model=None):
        if config.anneal_lr or config.complete_episode_rollout:
            raise ValueError('Independent-court experiment requires fixed rollouts and learning rates')
        super().__init__(config, device, model=model)
        if not isinstance(self.model, PikachuIndependentCourts):
            raise TypeError('Independent court PPO requires PikachuIndependentCourts')
        self.optimizer = CourtOptimizers(self.model.court_models, config)

    def learn(self, targets):
        # compute_returns is inherited unchanged: GAE is computed along each
        # physical world's time axis before any court mask or flattening.
        config = self.config
        obs = self.obs_buf.reshape(-1, config.observation_dim)
        sides = PikachuSideHeads._side(obs)
        actions = self.actions_buf.flatten()
        old_logprobs, old_values = self.logprobs_buf.flatten(), self.values_buf.flatten()
        advantages, returns = (value.flatten() for value in targets)
        valid = (torch.ones(len(obs), dtype=torch.bool, device=self.device)
                 if self.valid_buf is None else self.valid_buf.flatten())
        target_size = config.batch_size // config.num_minibatches
        result, aggregate = {}, []
        for court_index, (side, model) in enumerate(self.model.court_models.items()):
            indices = (valid & (sides == court_index)).nonzero().flatten().cpu().numpy()
            count = len(indices)
            result[side+'_transitions'] = count
            if count < (2 if config.norm_adv else 1):
                result[side+'_ppo_optimizer_steps'] = 0
                continue
            # Court occupancy need not be 50/50. Use every sample once per epoch
            # with approximately the original minibatch size; never a singleton
            # when unbiased advantage std is required.
            number = min(math.ceil(count / target_size), count // (2 if config.norm_adv else 1))
            optimizer = self.optimizer.by_side[side]
            metrics, norms, auxiliary = [], [], []
            epochs = 0
            for epoch in range(config.update_epochs):
                np.random.shuffle(indices)
                for mb in np.array_split(indices, number):
                    mb = torch.as_tensor(mb, dtype=torch.long, device=obs.device)
                    if self.sigreg is None:
                        _, logprob, entropy, value = model.get_action_and_value(obs[mb, :35], actions[mb])
                    else:
                        logprob, entropy, value, representations = model.get_action_value_and_representations(
                            obs[mb, :35], actions[mb])
                    losses = clipped_losses(logprob, old_logprobs[mb], entropy, value,
                        old_values[mb], advantages[mb], returns[mb], config)
                    loss = losses[0]
                    if self.sigreg is not None:
                        regularization = torch.stack([torch.stack(self.sigreg(z)) for z in representations]).mean(0)
                        loss = loss + config.sigreg_lambda * regularization[0]
                        auxiliary.append(regularization.detach())
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if config.max_grad_norm > 0:
                        norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(),
                            config.max_grad_norm, error_if_nonfinite=True).detach())
                    optimizer.step()
                    metrics.append(torch.stack((loss, *losses[1:], value.detach().mean())).detach())
                epochs = epoch + 1
                if config.target_kl is not None and losses[5].item() > config.target_kl:
                    break
            names = ('total_loss', 'policy_loss', 'value_loss', 'policy_entropy',
                     'old_approx_kl', 'approx_kl', 'clip_fraction', 'mean_value')
            local = dict(zip(names, torch.stack(metrics).mean(0).cpu().tolist()))
            local.update(ppo_update_epochs=epochs, ppo_optimizer_steps=len(metrics))
            old, truth = (v[indices].detach().cpu().numpy() for v in (old_values, returns))
            variance = np.var(truth)
            local['explained_variance'] = float(1-np.var(truth-old)/variance) if variance > 0 else None
            if norms:
                values = torch.stack(norms)
                local['grad_norm_mean'], local['grad_norm_max'] = values.mean().item(), values.max().item()
            if auxiliary:
                reg, real, imaginary = torch.stack(auxiliary).mean(0).cpu().tolist()
                local.update(sigreg_loss=reg, sigreg_real_loss=real, sigreg_imaginary_loss=imaginary,
                             sigreg_weighted_loss=config.sigreg_lambda*reg)
            result.update({side+'_'+key: value for key, value in local.items()})
            aggregate.append((count, local))
        if not aggregate:
            raise ValueError('Insufficient valid PPO transitions on either court')
        for key in ('total_loss', 'mean_value', 'policy_loss', 'value_loss', 'policy_entropy',
                    'old_approx_kl', 'approx_kl', 'clip_fraction'):
            result[key] = sum(count*local[key] for count, local in aggregate) / sum(n for n, _ in aggregate)
        result['ppo_optimizer_steps'] = sum(local['ppo_optimizer_steps'] for _, local in aggregate)
        result['ppo_update_epochs'] = max(local['ppo_update_epochs'] for _, local in aggregate)
        result['rollout_terminal_coverage'] = getattr(self, 'rollout_terminal_coverage', None)
        self.last_learning_metrics = result
        return result['total_loss'], result['mean_value']
