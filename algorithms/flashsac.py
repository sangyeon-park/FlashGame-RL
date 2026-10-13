"""FlashSAC discrete update and exploration adaptation."""
import copy
import importlib.util
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from runtime.paths import resource_path
from configs.off_policy import FastConfig
from models.flash import FlashActor, FlashCritic, normalize_weights
def collect_events(before, after, c):
    """Integer physical-frame clocks, independent of env batch shape."""
    return sum(i>c.learning_starts for i in range(
        ((before//c.collect_frames)+1)*c.collect_frames,after+1,c.collect_frames)) * c.updates_per_collect


def project_distribution(probabilities, values, low, high):
    """C51 projection, conserving mass including exact support endpoints."""
    atoms=probabilities.shape[-1];flat_p=probabilities.reshape(-1,atoms)
    b=(values.clamp(low,high)-low)/((high-low)/(atoms-1))
    b=b.reshape(-1,atoms);lower=b.floor().long();upper=(lower+1).clamp(max=atoms-1)
    frac=b-lower.float();out=torch.zeros_like(flat_p)
    out.scatter_add_(1,lower,flat_p*(1-frac));out.scatter_add_(1,upper,flat_p*frac)
    return out.reshape(probabilities.shape)


class RewardScale:
    """Official running-return variance/max scale, reset using native done masks."""
    def __init__(self,c):
        self.gamma=c.gamma;self.limit=c.v_max;self.returns=np.zeros(c.num_envs,np.float64)
        self.count=0.;self.mean=0.;self.var=1.;self.maximum=0.
    def observe(self,rewards,dones):
        self.returns=self.gamma*(~np.asarray(dones))*self.returns+np.asarray(rewards)
        x=self.returns;delta=x.mean()-self.mean;new=self.count+len(x)
        m2=self.var*(self.count+1e-8)+x.var()*len(x)+delta**2*self.count*len(x)/new
        self.mean+=delta*len(x)/new;self.var=m2/new;self.count=new
        self.maximum=max(self.maximum,float(np.abs(x).max()))
    @property
    def denominator(self):return max(math.sqrt(self.var+1e-8),self.maximum/self.limit)


from algorithms.interfaces import ReplayAlgorithm

class FlashAgent(ReplayAlgorithm):
    def __init__(self,c,device,*,networks=None):
        c.validate();self.config=c;self.device=torch.device(device);self.updates=0
        from models.registry import build_training_networks
        networks=build_training_networks(c,device) if networks is None else networks
        self.actor=networks['actor'];self.q=networks['q']
        self.target=copy.deepcopy(self.q);self.support=torch.linspace(c.v_min,c.v_max,c.num_atoms,device=device)
        self.log_alpha=nn.Parameter(torch.tensor(math.log(c.initial_alpha),device=device))
        fused=self.device.type=='cuda'
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=c.lr,fused=fused)
        self.qo=torch.optim.Adam(self.q.parameters(),lr=c.lr,fused=fused)
        self.to=torch.optim.Adam([self.log_alpha],lr=c.lr,fused=fused)
        self.reward_scale=RewardScale(c)
        self.noise=None;self.remaining=None;self.interaction_frames=0;self.diagnostics={}
    def entropy_coefficient(self):
        c=self.config
        if not c.completion_aligned:return self.log_alpha.exp().detach()
        fraction=max(0.,1-self.interaction_frames/(c.total_timesteps*c.entropy_anneal_fraction))
        return torch.tensor(c.entropy_time_fraction*fraction/(c.completion_horizon*math.log(c.action_dim)),device=self.device)
    @torch.no_grad()
    def act(self,obs,dones=None):
        # Categorical counterpart of repeated Gaussian noise: hold Gumbel noise,
        # recompute logits each frame. This is not action repeat or paper Gaussian noise.
        n=len(obs)
        if self.noise is None:
            self.noise=torch.zeros(n,16,device=self.device);self.remaining=torch.zeros(n,device=self.device,dtype=torch.long)
        reset=self.remaining<=0
        if dones is not None:reset=reset|dones.to(self.device)
        noise=-torch.log(-torch.log(torch.rand_like(self.noise).clamp(1e-6,1-1e-6)))
        k=torch.arange(1,self.config.noise_max_repeat+1,device=self.device).float()
        repeat=torch.multinomial(k.pow(-self.config.noise_zeta),n,replacement=True)+1
        self.noise=torch.where(reset[:,None],noise,self.noise)
        self.remaining=torch.where(reset,repeat,self.remaining)-1
        action=(self.actor(obs)+self.noise).argmax(1)
        return action,action
    def update(self,data):
        obs,nxt,actions,rewards,dones=data;c=self.config;n=len(obs)
        if c.normalize_reward:rewards=rewards/self.reward_scale.denominator
        combined=torch.cat([obs,nxt])
        with torch.no_grad():
            lp=F.log_softmax(self.actor(nxt),-1);p=lp.exp();alpha=self.entropy_coefficient()
            backup_entropy=-(p*lp).sum(-1)
            discounted_entropy_bonus=(lp.new_zeros(()) if c.completion_aligned else
                c.gamma*alpha*((~dones).float()*backup_entropy).mean())
            z=F.softmax(self.target(combined,True)[:,n:],-1)
            q=(z*self.support).sum(-1);which=q.argmin(0)
            chosen=z.gather(0,which[None,:,:,None].expand(1,n,16,c.num_atoms)).squeeze(0)
            # Reward-only backup learns completion return; entropy is solely an
            # annealed actor optimization aid in completion-aligned mode.
            entropy_term=torch.zeros_like(lp[:,:,None]) if c.completion_aligned else alpha*lp[:,:,None]
            values=rewards[:,None,None]+(~dones).float()[:,None,None]*c.gamma*(self.support[None,None,:]-entropy_term)
            target=(project_distribution(chosen,values,c.v_min,c.v_max)*p[:,:,None]).sum(1)
            outside_mass=(chosen*p[:,:,None]*((values<c.v_min)|(values>c.v_max))).sum()/n
        logits=self.q(combined,True)[:,:n]
        selected=logits.gather(2,actions[None,:,None,None].long().expand(2,n,1,c.num_atoms)).squeeze(2)
        qloss=-(target[None]*F.log_softmax(selected,-1)).sum(-1).mean()
        if (self.updates+1)%20==0:
            with torch.no_grad():
                infer_q=(F.softmax(self.q(obs,False),-1)*self.support).sum(-1)
                infer_selected=infer_q.gather(2,actions[None,:,None].long().expand(2,n,1)).squeeze(-1)
                train_mean=(F.softmax(selected,-1)*self.support).sum(-1)
                self.diagnostics['q_train_inference_gap']=(train_mean-infer_selected).abs().mean()
        self.qo.zero_grad(set_to_none=True);qloss.backward();self.qo.step();normalize_weights(self.q)
        self.updates+=1;metrics={'critic_loss':qloss.detach()}
        if self.updates%c.policy_frequency==0:
            lp=F.log_softmax(self.actor.logits(combined,True)[:n],-1);p=lp.exp()
            with torch.no_grad():q=(F.softmax(self.q(obs,False),-1)*self.support).sum(-1).min(0).values
            loss=(p*(alpha*lp-q)).sum(-1).mean()
            self.ao.zero_grad(set_to_none=True);loss.backward();self.ao.step();normalize_weights(self.actor)
            entropy=-(p.detach()*lp.detach()).sum(-1).mean()
            if not c.completion_aligned:
                tloss=self.log_alpha.exp()*(entropy-c.categorical_entropy_scale*math.log(16))
                self.to.zero_grad(set_to_none=True);tloss.backward();self.to.step()
            metrics.update(actor_loss=loss.detach(),policy_entropy=entropy,alpha=self.entropy_coefficient())
        with torch.no_grad():
            prediction=(F.softmax(selected,-1)*self.support).sum(-1)
            target_mean=(target*self.support).sum(-1)
            metrics.update(q_mean=prediction.mean(),q_min=prediction.min(),q_max=prediction.max(),
                target_q_mean=target_mean.mean(),td_mean_abs=(prediction-target_mean).abs().mean(),
                target_boundary_mass=(target[:,0]+target[:,-1]).mean(),
                projected_outside_mass=outside_mass,
                reward_mean=rewards.mean(),reward_abs_max=rewards.abs().max(),
                replay_done_rate=dones.float().mean(),reward_denominator=lp.new_tensor(self.reward_scale.denominator if c.normalize_reward else 1.),
                backup_policy_entropy=backup_entropy.mean(),discounted_backup_entropy_bonus=discounted_entropy_bonus)
            if self.updates%20==0:
                infer_lp=F.log_softmax(self.actor(obs),-1)
                self.diagnostics['actor_entropy_inference']=-(infer_lp.exp()*infer_lp).sum(-1).mean()
            metrics.update(self.diagnostics)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()),list(self.q.parameters()),c.tau)
        budget_updates=max(1,c.total_timesteps//c.collect_frames*c.updates_per_collect)
        lr=c.lr_end+(c.lr-c.lr_end)*.5*(1+math.cos(math.pi*min(1,self.updates/budget_updates)))
        for opt in (self.ao,self.qo,self.to):
            for group in opt.param_groups:group['lr']=lr
        if not torch.isfinite(torch.stack(list(metrics.values()))).all():raise RuntimeError('Nonfinite Flash adaptation')
        return metrics

