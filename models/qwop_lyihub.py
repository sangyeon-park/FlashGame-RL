"""Original LYiHub shared Linear/Tanh architecture, with local PPO interfaces."""
from torch import nn
from models.heads import ActorCritic

class LYiHubActorCritic(ActorCritic):
    # Same Linear construction order/default initialization as the upstream
    # ActorCritic(obs_dim, action_dim, hidden_sizes=(512,512)).
    diagnostic_activation_types=(nn.Tanh,)
    def __init__(self,config):
        if config.get('layer_norm',False):raise ValueError('Original LYiHub Tanh network has no LayerNorm')
        super().__init__(config['hidden_size'],False,config['observation_dim'],config['action_dim'])
        self.linear[3]=nn.Tanh();self.linear[6]=nn.Tanh()
    def diagnostic_activations(self):
        return tuple(module for module in self.linear.modules() if isinstance(module,nn.Tanh))
