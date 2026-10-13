"""FlashSAC actor/critic modules with original parameter names."""
import copy
import importlib.util
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from runtime.paths import resource_path
from models.flash_layers import (FlashSACEmbedder, FlashSACBlock, UnitRMSNorm, UnitLinear, EnsembleFlashSACEmbedder, EnsembleFlashSACBlock, EnsembleUnitRMSNorm, EnsembleUnitLinear)
@torch.no_grad()
def normalize_weights(model):
    for m in model.modules():
        if hasattr(m,'normalize_parameters'):m.normalize_parameters()


from models.interfaces import FeatureModel

class FlashActor(FeatureModel):
    def __init__(self,c):
        super().__init__();self.embedder=FlashSACEmbedder(c.observation_dim,c.actor_hidden)
        self.encoder=nn.ModuleList([FlashSACBlock(c.actor_hidden) for _ in range(c.num_blocks)])
        self.post_norm=UnitRMSNorm(c.actor_hidden);self.head=UnitLinear(c.actor_hidden,16)
        self.bias=nn.Parameter(torch.zeros(16));normalize_weights(self)
    def forward_features(self,x,training=False):
        x=self.embedder(x.float(),training)
        for block in self.encoder:x=block(x,training)
        return self.post_norm(x)
    def logits(self,x,training=False):return self.head(self.forward_features(x,training))+self.bias
    def forward(self,x):return self.logits(x,False)


class FlashCritic(nn.Module):
    def __init__(self,c):
        super().__init__();self.atoms=c.num_atoms
        self.embedder=EnsembleFlashSACEmbedder(2,c.observation_dim,c.critic_hidden)
        self.encoder=nn.ModuleList([EnsembleFlashSACBlock(2,c.critic_hidden) for _ in range(c.num_blocks)])
        self.post_norm=EnsembleUnitRMSNorm(2,c.critic_hidden)
        self.head=EnsembleUnitLinear(2,c.critic_hidden,16*c.num_atoms)
        self.bias=nn.Parameter(torch.zeros(2,16*c.num_atoms));normalize_weights(self)
    def forward(self,x,training=False):
        x=self.embedder(x.float().unsqueeze(0).expand(2,-1,-1),training)
        for block in self.encoder:x=block(x,training)
        return (self.head(self.post_norm(x))+self.bias[:,None]).reshape(2,-1,16,self.atoms)

