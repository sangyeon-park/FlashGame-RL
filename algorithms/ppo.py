"""On-policy PPO clipped updates and GAE, adapted from pinned CleanRL ppo.py."""


import numpy as np
import torch

from configs.schema import PPOConfig
from training.optimizers import create_optimizer
from models.heads import ActorCritic
from training.regularization import SIGReg


def clipped_losses(new_logprob, old_logprob, entropy, new_value, old_value,
                   advantages, returns, config):
    logratio = new_logprob - old_logprob
    ratio = logratio.exp()
    if config.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    policy_loss = torch.maximum(-advantages * ratio,
        -advantages * ratio.clamp(1-config.clip_coef, 1+config.clip_coef)).mean()
    new_value = new_value.flatten()
    value_error = (new_value - returns).square()
    if config.clip_vloss:
        clipped_value = old_value + (new_value - old_value).clamp(-config.clip_coef, config.clip_coef)
        value_error = torch.maximum(value_error, (clipped_value - returns).square())
    value_loss = .5 * value_error.mean()
    mean_entropy = entropy.mean()
    loss = policy_loss - config.ent_coef * mean_entropy + config.vf_coef * value_loss
    with torch.no_grad():
        old_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clip_fraction = ((ratio - 1).abs() > config.clip_coef).float().mean()
    return loss, policy_loss, value_loss, mean_entropy, old_kl, approx_kl, clip_fraction


from algorithms.interfaces import RolloutAlgorithm

class PPOAgent(RolloutAlgorithm):
    def __init__(self, config: PPOConfig, device, *, model=None):
        config.validate()
        self.config = config
        self.device = torch.device(device)
        from models.registry import build_model
        self.model = (model if model is not None else build_model(config.to_dict())).to(self.device)
        self.optimizer = create_optimizer(self.model.parameters(), config)
        self.sigreg = (SIGReg(config.hidden_size, config.sigreg_num_slices,
            config.sigreg_num_t, config.sigreg_t_max).to(self.device)
            if config.sigreg_lambda > 0 else None)
        shape = (config.num_steps, config.num_envs)
        self.obs_buf = torch.zeros((*shape, config.observation_dim), device=self.device)
        self.actions_buf = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.logprobs_buf = torch.zeros(shape, device=self.device)
        self.rewards_buf = torch.zeros(shape, device=self.device)
        self.values_buf = torch.zeros(shape, device=self.device)
        self.terminated_buf = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.truncated_buf = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.trunc_bootstrap_values_buf = torch.zeros(shape, device=self.device)
        self.transition_frames_buf = torch.ones(shape,dtype=torch.long,device=self.device)
        self._uses_frame_durations = False
        self.last_learning_metrics = {}
        self.valid_buf = (torch.zeros(shape,dtype=torch.bool,device=self.device)
                          if config.complete_episode_rollout else None)
        self.intrinsic = None
        if config.intrinsic != 'none':
            from algorithms.intrinsic import IntrinsicReward
            self.intrinsic = IntrinsicReward(config, self.device)
            # s' of each transition: the next rollout observation, or the final one where an episode ended.
            self.final_obs_buf = torch.zeros_like(self.obs_buf)

    @torch.no_grad()
    def begin_complete_batch(self):
        if self.valid_buf is None:
            raise ValueError('Complete-episode buffers are not enabled')
        # Padding contributes neither targets, optimization, nor frame counts.
        self.valid_buf.zero_()
        self.rewards_buf.zero_()
        self.terminated_buf.fill_(True)
        self.truncated_buf.zero_()
        self.trunc_bootstrap_values_buf.zero_()
        self.transition_frames_buf.zero_()

    @torch.no_grad()
    def act(self, step, obs, active_mask=None):
        if active_mask is not None:
            if self.valid_buf is None:
                raise ValueError('Masked actions require complete-episode buffers')
            active_mask=torch.as_tensor(active_mask,dtype=torch.bool,device=self.device)
            if active_mask.shape!=(self.config.num_envs,) or not active_mask.any():
                raise ValueError('Invalid or empty active-world mask')
            self.valid_buf[step].copy_(active_mask)
            action,logprob,_,value=self.model.get_action_and_value(obs[active_mask])
            self.obs_buf[step,active_mask]=obs[active_mask]
            self.actions_buf[step,active_mask]=action
            self.logprobs_buf[step,active_mask]=logprob
            self.values_buf[step,active_mask]=value.flatten()
            all_actions=torch.zeros(self.config.num_envs,dtype=torch.long,device=self.device)
            all_actions[active_mask]=action
            return all_actions
        self.obs_buf[step].copy_(obs)
        action, logprob, _, value = self.model.get_action_and_value(obs)
        self.actions_buf[step].copy_(action)
        self.logprobs_buf[step].copy_(logprob)
        self.values_buf[step].copy_(value.flatten())
        return action

    @torch.no_grad()
    def record_outcomes(self, step, reward, terminated, truncated, final_obs, transition_frames=None):
        self.rewards_buf[step].copy_(reward)
        self.terminated_buf[step].copy_(terminated)
        self.truncated_buf[step].copy_(truncated)
        if self.intrinsic is not None and final_obs is not None:
            self.final_obs_buf[step].copy_(final_obs)
        if transition_frames is None:
            self.transition_frames_buf[step].fill_(1)
        else:
            self.transition_frames_buf[step].copy_(transition_frames)
            self._uses_frame_durations = True
        # Bootstrap values are read only at truncations. On CPU skip the
        # full-batch critic pass when none occurred; on CUDA the check would
        # synchronize every frame, so the pass stays unconditional there.
        if final_obs is not None and (self.device.type != 'cpu' or self.truncated_buf[step].any()):
            self.trunc_bootstrap_values_buf[step].copy_(self.model.get_value(final_obs).flatten())

    def next_observations(self, next_obs):
        following = torch.cat([self.obs_buf[1:], next_obs[None].to(self.obs_buf)])
        ended = (self.terminated_buf | self.truncated_buf)[..., None]
        return torch.where(ended, self.final_obs_buf, following)

    @torch.no_grad()
    def compute_returns(self, next_obs):
        if self.intrinsic is not None:
            shape = self.rewards_buf.shape
            self.next_obs_buf = self.next_observations(next_obs)
            bonus = self.intrinsic.rewards(self.obs_buf.reshape(-1, self.config.observation_dim),
                self.actions_buf.flatten(), self.next_obs_buf.reshape(-1, self.config.observation_dim))
            self.rewards_buf += bonus.reshape(shape)
        advantages = torch.zeros_like(self.rewards_buf)
        next_value = (torch.zeros(self.config.num_envs,device=self.device) if self.valid_buf is not None
                      else self.model.get_value(next_obs).flatten())
        boundaries=self.terminated_buf|self.truncated_buf
        reaches_terminal=boundaries.flip(0).long().cumsum(0).flip(0)>0
        self.rollout_terminal_coverage=float((reaches_terminal[self.valid_buf] if self.valid_buf is not None
                                             else reaches_terminal).float().mean())
        if self.config.gamma==1. and self.config.gae_lambda==1.:
            # Direct MC recurrence avoids cancellation of changing V estimates
            # in the telescoping TD sum. Preserve incomplete-tail/truncation
            # bootstraps; learning-terminated finite timeouts override them.
            returns=torch.empty_like(self.rewards_buf)
            running=next_value.double()
            for t in reversed(range(self.config.num_steps)):
                running=torch.where(self.truncated_buf[t],
                    self.trunc_bootstrap_values_buf[t].double(),running)
                running=torch.where(self.terminated_buf[t],torch.zeros_like(running),running)
                running=self.rewards_buf[t].double()+running
                returns[t]=running
            advantages=returns-self.values_buf
            if self.valid_buf is not None:
                advantages=torch.where(self.valid_buf,advantages,0.)
                returns=torch.where(self.valid_buf,returns,0.)
            return advantages,returns
        last_gae = torch.zeros(self.config.num_envs, device=self.device)
        for t in reversed(range(self.config.num_steps)):
            duration = self.transition_frames_buf[t]
            discount = (self.config.gamma ** duration if self._uses_frame_durations else self.config.gamma)
            trace_coefficient = ((self.config.gamma*self.config.gae_lambda) ** duration
                if self._uses_frame_durations else self.config.gamma*self.config.gae_lambda)
            following_value = next_value if t == self.config.num_steps-1 else self.values_buf[t+1]
            following_value = torch.where(self.truncated_buf[t],
                self.trunc_bootstrap_values_buf[t], following_value)
            bootstrap = torch.where(self.terminated_buf[t], torch.zeros_like(following_value), following_value)
            delta = self.rewards_buf[t] + discount * bootstrap - self.values_buf[t]
            continuation = (~(self.terminated_buf[t] | self.truncated_buf[t])).float()
            last_gae = delta + trace_coefficient * continuation * last_gae
            advantages[t] = last_gae
        return advantages, advantages + self.values_buf

    def learn(self, targets):
        advantages, returns = targets
        config = self.config
        obs = self.obs_buf.reshape(-1, config.observation_dim)
        actions = self.actions_buf.flatten()
        old_logprobs, old_values = self.logprobs_buf.flatten(), self.values_buf.flatten()
        advantages, returns = advantages.flatten(), returns.flatten()
        indices = (np.arange(config.batch_size) if self.valid_buf is None else
                   self.valid_buf.flatten().nonzero().flatten().cpu().numpy())
        valid_count=len(indices)
        if valid_count < (2 if config.norm_adv else 1):
            raise ValueError('Insufficient valid PPO transitions')
        valid_indices=indices.copy() if self.valid_buf is not None else None
        minibatch_size = config.batch_size // config.num_minibatches
        metrics, auxiliary, grad_norms, intrinsic_metrics = [], [], [], []
        if self.intrinsic is not None:
            next_obs = self.next_obs_buf.reshape(-1, config.observation_dim)
        epochs = 0
        for epoch in range(config.update_epochs):
            np.random.shuffle(indices)
            minibatches=(np.array_split(indices,min(config.num_minibatches,valid_count//(2 if config.norm_adv else 1)))
                         if self.valid_buf is not None else
                         (indices[start:start+minibatch_size] for start in range(0,config.batch_size,minibatch_size)))
            for mb in minibatches:
                # One index tensor per minibatch; a NumPy index is re-uploaded for every buffer it indexes.
                mb = torch.as_tensor(mb, dtype=torch.long, device=obs.device)
                if self.sigreg is None:
                    _, logprob, entropy, value = self.model.get_action_and_value(obs[mb], actions[mb])
                else:
                    logprob, entropy, value, representations = self.model.get_action_value_and_representations(obs[mb], actions[mb])
                losses = clipped_losses(logprob, old_logprobs[mb], entropy, value,
                    old_values[mb], advantages[mb], returns[mb], config)
                total_loss = losses[0]
                if self.sigreg is not None:
                    regularization = torch.stack([torch.stack(self.sigreg(z)) for z in representations]).mean(0)
                    total_loss = total_loss + config.sigreg_lambda * regularization[0]
                    auxiliary.append(regularization.detach())
                self.optimizer.zero_grad()
                total_loss.backward()
                if config.max_grad_norm > 0:
                    grad_norms.append(torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.max_grad_norm,
                                                   error_if_nonfinite=True).detach())
                self.optimizer.step()
                metrics.append(torch.stack((total_loss, *losses[1:], value.detach().mean())).detach())
            if self.intrinsic is not None:
                # The bonus network sees the same samples per epoch in fewer, larger minibatches (one
                # update costs about as much at 512 samples as at 128 on the GPU).
                for chunk in np.array_split(np.random.permutation(indices), max(1, len(indices)//512)):
                    intrinsic_metrics.append(self.intrinsic.update(obs[chunk], actions[chunk], next_obs[chunk]))
            epochs = epoch+1
            # Match CleanRL's last-minibatch KL check at each epoch boundary.
            if config.target_kl is not None and losses[5].item() > config.target_kl:
                break
        names = ("total_loss", "policy_loss", "value_loss", "policy_entropy",
                 "old_approx_kl", "approx_kl", "clip_fraction", "mean_value")
        result = dict(zip(names, torch.stack(metrics).mean(0).cpu().tolist()))
        result.update(ppo_update_epochs=epochs, ppo_optimizer_steps=len(metrics))
        if self.valid_buf is not None:
            result.update(valid_transitions=valid_count,padded_transitions=config.batch_size-valid_count)
        result['rollout_terminal_coverage']=getattr(self,'rollout_terminal_coverage',None)
        if grad_norms:
            norms=torch.stack(grad_norms)
            result['grad_norm_mean'],result['grad_norm_max']=torch.stack((norms.mean(),norms.max())).cpu().tolist()
        if old_values.device.type == 'cuda' and valid_indices is None:
            # Reduce diagnostic statistics on device, without copying rollout targets.
            variance = returns.detach().var(correction=0)
            residual = (returns-old_values).detach().var(correction=0)
            variance_value,ev = torch.stack((variance,1-residual/variance)).cpu().tolist()
            result['explained_variance'] = ev if variance_value > 0 else None
        else:
            old, truth = ((old_values[valid_indices].detach().cpu().numpy(),returns[valid_indices].detach().cpu().numpy())
                          if valid_indices is not None else
                          (old_values.detach().cpu().numpy(),returns.detach().cpu().numpy()))
            variance = np.var(truth)
            result["explained_variance"] = float(1 - np.var(truth-old)/variance) if variance > 0 else None
        if auxiliary:
            reg, real, imaginary = torch.stack(auxiliary).mean(0).cpu().tolist()
            result.update(sigreg_loss=reg, sigreg_real_loss=real,
                sigreg_imaginary_loss=imaginary, sigreg_weighted_loss=config.sigreg_lambda*reg)
        if intrinsic_metrics:
            for key in intrinsic_metrics[0]:
                result[key] = float(torch.stack([m[key] for m in intrinsic_metrics]).mean())
            result.update({key: float(value) for key, value in self.intrinsic.last_metrics.items()})
        self.last_learning_metrics = result
        return result["total_loss"], result["mean_value"]

    def set_learning_rate(self, learning_rate):
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
