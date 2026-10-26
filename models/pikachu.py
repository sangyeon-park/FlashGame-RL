"""Pikachu court routing for shared heads or fully independent actor-critics."""
import torch
from torch import nn
from torch.distributions import Categorical

from models.interfaces import ActorCriticModel
from models.mlp import MLP
from models.heads import ActorCritic


class PikachuRightCourt(ActorCritic):
    """One35-feature actor-critic for right-court-only training/evaluation."""
    def __init__(self,hidden_size=512,layer_norm=False):
        super().__init__(hidden_size,layer_norm,35,18)

    @staticmethod
    def _input(x):
        if x.ndim!=2 or x.shape[1]!=36:
            raise ValueError('Right-court policy requires36columns and physical side+1')
        if x.device.type=='cuda':
            torch._assert_async((x[:,35]==1).all(),'Right-court policy requires physical side+1')
        elif not torch.all(x[:,35]==1):
            raise ValueError('Right-court policy requires36columns and physical side+1')
        return x[:,:35]

    def forward_features(self,x):
        return super().forward_features(self._input(x))

    def get_action_value_and_representations(self,x,action):
        return super().get_action_value_and_representations(self._input(x),action)


class PikachuLeftCourt(PikachuRightCourt):
    """An independent35-feature actor-critic restricted to physical left."""
    @staticmethod
    def _input(x):
        if x.ndim!=2 or x.shape[1]!=36:
            raise ValueError('Left-court policy requires36columns and physical side-1')
        if x.device.type=='cuda':
            torch._assert_async((x[:,35]==-1).all(),'Left-court policy requires physical side-1')
        elif not torch.all(x[:,35]==-1):
            raise ValueError('Left-court policy requires36columns and physical side-1')
        return x[:,:35]


class PikachuSideHeads(ActorCriticModel):
    """The transport observation is 35 features plus a side routing tag.

    The side tag never enters the shared trunk. Only the selected 18 logits
    form the categorical distribution, and each court has its own scalar V.
    """
    def __init__(self, hidden_size=512, layer_norm=False):
        super().__init__()
        self.hidden_size=hidden_size
        trunk=MLP(hidden_size,layer_norm,35,36)
        self.linear=trunk.linear
        self.final=trunk.final
        self.value_head=nn.Linear(hidden_size,2)

    @staticmethod
    def _side(x):
        if x.ndim!=2 or x.shape[1]!=36:
            raise ValueError('Expected 35 normalized features plus a side routing tag')
        if not torch.all((x[:,35]==-1)|(x[:,35]==1)):
            raise ValueError('Side routing tag must be -1 (left) or +1 (right)')
        return (x[:,35]>0).long()

    def forward_features(self,x):
        self._side(x)
        return self.linear(x[:,:35].float())

    def _outputs(self,x,features):
        side=self._side(x)
        rows=torch.arange(len(x),device=x.device)
        logits=self.final(features).reshape(-1,2,18)[rows,side]
        values=self.value_head(features)[rows,side,None]
        return logits,values

    def forward(self,x):
        return self._outputs(x,self.forward_features(x))[0]

    def get_value(self,x):
        return self._outputs(x,self.forward_features(x))[1]

    def get_action_and_value(self,x,action=None):
        logits,value=self._outputs(x,self.forward_features(x))
        distribution=Categorical(logits=logits)
        action=distribution.sample() if action is None else action
        return action,distribution.log_prob(action),distribution.entropy(),value

    def get_action_value_and_representations(self,x,action):
        self._side(x)
        representation=x[:,:35].float()
        for layer in list(self.linear.children())[:-1]:representation=layer(representation)
        logits,value=self._outputs(x,self.linear[-1](representation))
        distribution=Categorical(logits=logits)
        return distribution.log_prob(action),distribution.entropy(),value,[representation]


class PikachuIndependentCourts(ActorCriticModel):
    """Two complete, untied actor-critics; physical court only routes samples.

    Both networks retain the canonical-left 35-feature observation. Checkpoints
    contain both named networks so evaluation can select the correct court.
    """
    def __init__(self, hidden_size=512, layer_norm=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.court_models = nn.ModuleDict({
            side: ActorCritic(hidden_size, layer_norm, 35, 18)
            for side in ('left', 'right')
        })

    def _routed(self, x, method):
        side = PikachuSideHeads._side(x)
        width = {'forward': 18, 'forward_features': self.hidden_size, 'get_value': 1}[method]
        output = x.new_empty((len(x), width), dtype=torch.float32)
        for index, model in enumerate(self.court_models.values()):
            mask = side == index
            if mask.any():
                output[mask] = getattr(model, method)(x[mask, :35])
        return output

    def forward(self, x):
        return self._routed(x, 'forward')

    def forward_features(self, x):
        return self._routed(x, 'forward_features')

    def get_value(self, x):
        return self._routed(x, 'get_value')

    def get_action_and_value(self, x, action=None):
        logits, value, _ = self._policy_value_representations(x)
        distribution = Categorical(logits=logits)
        action = distribution.sample() if action is None else action
        return action, distribution.log_prob(action), distribution.entropy(), value

    def get_action_value_and_representations(self, x, action):
        logits, value, representations = self._policy_value_representations(x)
        distribution = Categorical(logits=logits)
        return distribution.log_prob(action), distribution.entropy(), value, representations

    def _policy_value_representations(self, x):
        side = PikachuSideHeads._side(x)
        logits = x.new_empty((len(x), 18), dtype=torch.float32)
        value = x.new_empty((len(x), 1), dtype=torch.float32)
        representations = []
        for index, model in enumerate(self.court_models.values()):
            mask = side == index
            if mask.any():
                hidden = x[mask, :35].float()
                for layer in list(model.linear.children())[:-1]:
                    hidden = layer(hidden)
                representations.append(hidden)
                features = model.linear[-1](hidden)
                logits[mask], value[mask] = model.final(features), model.value_head(features)
        return logits, value, representations
