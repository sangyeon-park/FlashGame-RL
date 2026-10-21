"""Algorithm registry: capability validation and network injection."""
from algorithms.interfaces import AlgorithmDefinition

ALGORITHMS = {}
ALGORITHM_DEFINITIONS = {}
BUILTIN_ALGORITHMS = ('pqn','ppo','sac','flashsac_discrete','fasttd3_keys')

class BuiltinAlgorithm(AlgorithmDefinition):
    def __init__(self, name, games, model):
        self.name, self.supported_games, self.default_model = name, games, model
        self.extends_on_policy_games = name in ('pqn','ppo')
    def create(self, config, device, networks):
        if self.name == 'pqn':
            from algorithms.pqn import PQNAgent
            return PQNAgent(config, device, model=networks['model'])
        if self.name == 'ppo':
            from models.pikachu import PikachuIndependentCourts
            if isinstance(networks['model'], PikachuIndependentCourts):
                from algorithms.pikachu_ppo import IndependentCourtPPOAgent
                return IndependentCourtPPOAgent(config, device, model=networks['model'])
            from algorithms.ppo import PPOAgent
            return PPOAgent(config, device, model=networks['model'])
        if self.name == 'sac':
            from algorithms.sac import SACAgent
            return SACAgent(config, device, networks=networks)
        if self.name == 'flashsac_discrete':
            from algorithms.flashsac import FlashAgent
            return FlashAgent(config, device, networks=networks)
        from algorithms.fasttd3 import TD3Agent
        return TD3Agent(config, device, networks=networks)
    def train_main(self):
        if self.name in ('pqn','ppo'):
            import argparse
            parser=argparse.ArgumentParser(add_help=False)
            parser.add_argument('--game',default='walk-the-stork')
            selected,_=parser.parse_known_args()
            if selected.game not in self.supported_games:
                from training.extensions import train_main as main
            else:
                from training.cli_on_policy import main
        else:
            from training.train import replay_main as main
        return main()
    def evaluate_main(self):
        from training.evaluate import builtin_main
        return builtin_main()

def register_algorithm(definition):
    if not isinstance(definition, AlgorithmDefinition): raise TypeError('Expected AlgorithmDefinition')
    if not definition.name: raise ValueError('Algorithm name is required')
    if definition.name in ALGORITHMS: raise ValueError(f'Algorithm already registered: {definition.name}')
    ALGORITHMS[definition.name] = definition.supported_games
    ALGORITHM_DEFINITIONS[definition.name] = definition

for _name, _games, _model in [
    ('pqn',('walk-the-stork','struggling','qwop'),'mlp'),
    ('ppo',('walk-the-stork','struggling','qwop'),'mlp'),
    ('sac',('qwop',),'mlp'),
    ('flashsac_discrete',('qwop',),'flash_mlp'),
    ('fasttd3_keys',('qwop',),'fasttd3_mlp'),
]: register_algorithm(BuiltinAlgorithm(_name, _games, _model))

def algorithm_definition(name):
    if name not in ALGORITHM_DEFINITIONS: raise ValueError(f'Unknown algorithm: {name}')
    return ALGORITHM_DEFINITIONS[name]

def validate_combination(algorithm, game):
    definition = algorithm_definition(algorithm)
    if not definition.supports(game):
        raise ValueError(f'{algorithm} currently supports {definition.supported_games}, not {game}')

def make_algorithm(config, device='cpu', *, game=None, networks=None, model_name=None):
    config.validate()
    if game is not None: validate_combination(config.algorithm, game)
    from models.registry import build_training_networks
    networks = build_training_networks(config, device, model_name=model_name) if networks is None else networks
    if config.algorithm in ('pqn','ppo'):
        model = networks.get('model')
        required = ['forward', 'forward_features']
        if config.algorithm == 'ppo': required += ['get_value','get_action_and_value']
        if config.sigreg_lambda > 0:
            required += ['get_action_value_and_representations' if config.algorithm == 'ppo' else 'forward_with_representation']
        missing = [method for method in required if not callable(getattr(model, method, None))]
        if missing: raise TypeError(f'Model lacks {config.algorithm} capabilities: {missing}')
    return algorithm_definition(config.algorithm).create(config, device, networks)
