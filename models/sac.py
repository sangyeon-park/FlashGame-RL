"""Existing SAC categorical actor/Q network; initialization preserved."""
import copy
import importlib.util
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from runtime.paths import resource_path
from torch.distributions import Categorical
from models.interfaces import FeatureModel

class SACActor(FeatureModel):
    def __init__(self,hidden_size=512,observation_dim=None,action_dim=16,output_gain=1.):
        super().__init__()
        if observation_dim is None:
            from envs.qwop.html.state import observation_dim as input_dimension
            observation_dim=input_dimension()
        self.fc1=nn.Linear(observation_dim,hidden_size);self.fc2=nn.Linear(hidden_size,hidden_size)
        self.fc_logits=nn.Linear(hidden_size,action_dim)
        for layer in [self.fc1,self.fc2,self.fc_logits]:
            nn.init.kaiming_normal_(layer.weight);nn.init.constant_(layer.bias,0.)
        # Task adaptation: vector states include large obstacle/cache features.
        # Scale only the new actor's initial head, not its inputs or critic.
        with torch.no_grad():self.fc_logits.weight.mul_(output_gain)
    def forward_features(self,x):return F.relu(self.fc2(F.relu(self.fc1(x.float()))))
    def forward(self,x):return self.fc_logits(self.forward_features(x))
    def get_action(self,x):
        logits=self(x);distribution=Categorical(logits=logits)
        return distribution.sample(),F.log_softmax(logits,dim=1),distribution.probs

