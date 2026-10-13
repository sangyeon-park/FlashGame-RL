"""Network capabilities and factories, independent of rollout/replay/loss."""
from abc import ABC, abstractmethod
from torch import nn

class BaseModel(nn.Module, ABC):
    @abstractmethod
    def forward(self, observations):
        """Return learner outputs; discrete baselines use (batch, actions)."""

class FeatureModel(BaseModel):
    @abstractmethod
    def forward_features(self, observations):
        """Return the final hidden representation (batch, features)."""

    def diagnostic_activations(self):
        """Ordered activation modules used by shared plasticity diagnostics.

        Override if the model has auxiliary branches. ReLU is the current
        definition; architectures with another activation must declare their
        diagnostic semantics instead of pretending to measure ReLU dormancy.
        """
        return tuple(module for module in self.modules() if isinstance(module, nn.ReLU))

class QNetwork(FeatureModel):
    @abstractmethod
    def forward_with_representation(self, observations):
        """Return Q values and a signed representation for optional SIGReg."""

class ActorCriticModel(FeatureModel):
    @abstractmethod
    def get_value(self, observations):
        """Return V(s) with shape (batch,1)."""

    @abstractmethod
    def get_action_and_value(self, observations, action=None):
        """Return action, log probability, entropy and value."""

    @abstractmethod
    def get_action_value_and_representations(self, observations, action):
        """Return log probability, entropy, value and signed feature list."""

class ModelDefinition(ABC):
    """Registry factory. Separate build/evaluation from training network bundle.

    supported_algorithms is an explicit compatibility claim. build_networks
    may return actor/critics/targets for replay algorithms. Initialization
    order belongs to this factory and must be preserved for reproducibility.
    """
    name: str
    supported_algorithms: tuple[str, ...]

    @abstractmethod
    def build(self, config):
        """Construct the checkpoint/evaluation policy from a config dict."""

    def build_networks(self, config, device):
        return {'model': self.build(config.to_dict()).to(device)}
