"""Policy/model loading independent of trainer implementation."""
from models.mlp import MLP
from models.flash import FlashActor
from models.fasttd3 import TD3Actor
def build_fast_actor(c):return FlashActor(c) if c.algorithm=='flashsac_discrete' else TD3Actor(c)


def _build_builtin_model(config):
    """Load both algorithm checkpoints; old checkpoints default to PQN."""
    if config.get('algorithm') in ('flashsac_discrete','fasttd3_keys'):
        from configs.off_policy import FastConfig
        return build_fast_actor(FastConfig(**config))
    if config.get('algorithm')=='sac':
        from models.sac import SACActor
        return SACActor(config['hidden_size'],config.get('observation_dim',288),config.get('action_dim',16),config.get('actor_output_gain',1.))
    if config.get("algorithm", "pqn") == "ppo":
        from models.heads import ActorCritic, SeparateActorCritic
        architecture = config.get("network_architecture", "separate")
        if architecture not in ("shared", "separate"):
            raise ValueError(f"Unknown PPO network architecture: {architecture}")
        model = ActorCritic if architecture == "shared" else SeparateActorCritic
        if architecture == "separate":
            return model(config["hidden_size"], config["layer_norm"])
        return model(config["hidden_size"], config["layer_norm"],
                     config.get("observation_dim", 3), config.get("action_dim", 3))
    transform=None
    if config.get('qwop_completion_q_bounds'):
        from envs.qwop.html.reward import CompletionValueBounds
        transform=CompletionValueBounds()
    return MLP(config["hidden_size"], config["layer_norm"],
               config.get("observation_dim", 3), config.get("action_dim", 3),
               output_transform=transform,output_initialization=None if transform is None else transform.initialize)


def _build_builtin_training_networks(config,device):
    """Preserve network construction order, including old target initialization RNG."""
    c=config;algorithm=c.algorithm
    if algorithm in ('pqn','ppo'):return {'model':build_model(c.to_dict()).to(device)}
    if algorithm=='sac':
        from models.sac import SACActor
        def network(gain=1.):return SACActor(c.hidden_size,c.observation_dim,c.action_dim,gain).to(device)
        return dict(actor=network(c.actor_output_gain),q1=network(),q2=network(),t1=network(),t2=network())
    if algorithm=='flashsac_discrete':
        from models.flash import FlashCritic
        return dict(actor=FlashActor(c).to(device),q=FlashCritic(c).to(device))
    from models.fasttd3 import _td3_module
    actor=TD3Actor(c).to(device)
    q=_td3_module().Critic(n_obs=c.observation_dim,n_act=4,num_atoms=c.num_atoms,v_min=c.v_min,v_max=c.v_max,
        hidden_dim=c.critic_hidden,sim_type='',sim_dimension=64,seq_len=8).to(device)
    return dict(actor=actor,q=q)



from models.interfaces import ModelDefinition
MODELS = {}

class BuiltinModel(ModelDefinition):
    def __init__(self, name, algorithms):
        self.name, self.supported_algorithms = name, algorithms
    def build(self, config): return _build_builtin_model(config)
    def build_networks(self, config, device): return _build_builtin_training_networks(config, device)

def register_model(definition):
    if not isinstance(definition, ModelDefinition): raise TypeError('Expected ModelDefinition')
    if not definition.name or not definition.supported_algorithms: raise ValueError('Declare model name and supported algorithms')
    if definition.name in MODELS: raise ValueError(f'Model already registered: {definition.name}')
    MODELS[definition.name] = definition

for _name, _algorithms in [('mlp', ('pqn','ppo','sac')), ('flash_mlp', ('flashsac_discrete',)), ('fasttd3_mlp', ('fasttd3_keys',))]:
    register_model(BuiltinModel(_name, _algorithms))

class PikachuSideHeadsDefinition(ModelDefinition):
    name='pikachu_side_heads'
    supported_algorithms=('ppo',)

    def build(self,config):
        if config.get('observation_dim')!=36 or config.get('action_dim')!=18:
            raise ValueError('Pikachu side heads require 35 features + side tag and 18 actions')
        from models.pikachu import PikachuSideHeads
        return PikachuSideHeads(config['hidden_size'],config.get('layer_norm',False))


register_model(PikachuSideHeadsDefinition())


class PikachuIndependentCourtsDefinition(ModelDefinition):
    name='pikachu_independent_courts'
    supported_algorithms=('ppo',)

    def build(self,config):
        if config.get('observation_dim')!=36 or config.get('action_dim')!=18:
            raise ValueError('Independent Pikachu courts require 35 features + side tag and 18 actions')
        from models.pikachu import PikachuIndependentCourts
        return PikachuIndependentCourts(config['hidden_size'],config.get('layer_norm',False))


register_model(PikachuIndependentCourtsDefinition())

class PikachuRightCourtDefinition(ModelDefinition):
    name='pikachu_right_court'
    supported_algorithms=('ppo',)

    def build(self,config):
        if config.get('observation_dim')!=36 or config.get('action_dim')!=18:
            raise ValueError('Right-court Pikachu requires35features+side and18actions')
        from models.pikachu import PikachuRightCourt
        return PikachuRightCourt(config['hidden_size'],config.get('layer_norm',False))


register_model(PikachuRightCourtDefinition())

class PikachuLeftCourtDefinition(PikachuRightCourtDefinition):
    name='pikachu_left_court'

    def build(self,config):
        if config.get('observation_dim')!=36 or config.get('action_dim')!=18:
            raise ValueError('Left-court Pikachu requires35features+side and18actions')
        from models.pikachu import PikachuLeftCourt
        return PikachuLeftCourt(config['hidden_size'],config.get('layer_norm',False))


register_model(PikachuLeftCourtDefinition())


class FancyCNNDefinition(ModelDefinition):
    name='fancypants_cnn'
    supported_algorithms=('ppo',)

    def build(self,config):
        if config.get('network_architecture','shared')!='shared':
            raise ValueError('Fancy Pants CNN is a shared actor-critic trunk')
        from models.fancypants import FancyCNNActorCritic
        return FancyCNNActorCritic(config['hidden_size'],config.get('observation_dim'),config.get('action_dim',18))


register_model(FancyCNNDefinition())


class JukrimAttentionDefinition(ModelDefinition):
    name='jukrim_attention'
    supported_algorithms=('ppo',)

    def build(self,config):
        if config.get('network_architecture','shared')!='shared':
            raise ValueError('Jukrim attention is a shared actor-critic trunk')
        from models.jukrim import JukrimAttentionActorCritic
        return JukrimAttentionActorCritic(config['hidden_size'],config.get('layer_norm',False),
                                          config.get('observation_dim'),config.get('action_dim',9))


register_model(JukrimAttentionDefinition())


def model_definition(name, algorithm):
    if name not in MODELS: raise ValueError(f'Unknown model {name!r}; choose from {tuple(MODELS)}')
    definition = MODELS[name]
    if algorithm not in definition.supported_algorithms:
        raise ValueError(f'Model {name} does not support algorithm {algorithm}')
    return definition

def default_model_name(algorithm):
    from algorithms.registry import algorithm_definition
    return algorithm_definition(algorithm).default_model

def build_model(config):
    algorithm = config.get('algorithm', 'pqn')
    name = config.get('model') or default_model_name(algorithm)
    return model_definition(name, algorithm).build(config)

def build_training_networks(config, device, *, model_name=None):
    name = model_name or getattr(config, 'model', None) or default_model_name(config.algorithm)
    return model_definition(name, config.algorithm).build_networks(config, device)
