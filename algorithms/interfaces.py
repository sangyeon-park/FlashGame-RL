"""Learner contracts split by data lifecycle; factories select their trainer."""
from abc import ABC, abstractmethod

class RolloutAlgorithm(ABC):
    """On-policy learner. A trainer collects a rollout before learning."""
    @abstractmethod
    def act(self, step, observations, *args, **kwargs):
        """Choose actions and store rollout data; extra args are algorithm-specific."""

    @abstractmethod
    def record_outcomes(self, step, reward, terminated, truncated, final_obs, *args):
        """Record a transition; bootstrap truncation from final_obs, never reset obs."""

    @abstractmethod
    def compute_returns(self, next_observations):
        """Build algorithm-specific rollout targets."""

    @abstractmethod
    def learn(self, targets):
        """Update using the complete rollout."""

class ReplayAlgorithm(ABC):
    """Off-policy learner; policy collection and replay sampling belong to trainer."""
    @abstractmethod
    def update(self, batch):
        """Update one replay batch; target/actor schedules remain algorithm-specific."""

class AlgorithmDefinition(ABC):
    """Register construction, compatibility and CLI hooks as one extension.

    No universal update signature is forced onto PPO, SAC and latent TD3.
    New algorithms own config validation and their rollout/replay runner.
    """
    name: str
    supported_games: tuple[str, ...] = ()
    default_model: str = 'mlp'
    extends_on_policy_games: bool = False

    def supports(self, game):
        from envs.registry import game_spec, game_definition
        game = game_spec(game).id
        return game in self.supported_games or (self.extends_on_policy_games and
            self.name in game_definition(game).on_policy_algorithms)

    @abstractmethod
    def create(self, config, device, networks):
        """Construct learner with networks injected by model registry."""

    @abstractmethod
    def train_main(self):
        """Parse this algorithm's CLI arguments and run its trainer."""

    def evaluate_main(self):
        raise NotImplementedError(f'{self.name} must implement its checkpoint evaluation CLI')
