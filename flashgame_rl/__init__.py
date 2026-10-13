"""FlashGame-RL: state-based games with Gymnasium and native tensor batching."""
from envs.registry import GAMES, make, make_vector, make_tensor_env, register_game
from envs.interfaces import GameDefinition, GameSpec, BatchEnvironment

__version__='0.1.0'


def register_envs():
    from gymnasium.envs.registration import register,registry
    for spec in GAMES.values():
        if spec.gym_id not in registry:
            register(id=spec.gym_id,entry_point='envs.registry:make',vector_entry_point='envs.registry:make_vector',kwargs={'game':spec.id})


register_envs()
def register_model(definition):
    from models.registry import register_model as register
    return register(definition)

def register_algorithm(definition):
    from algorithms.registry import register_algorithm as register
    return register(definition)

__all__=['make','make_vector','make_tensor_env','register_envs','GAMES',
         'GameDefinition','GameSpec','BatchEnvironment','register_game','register_model','register_algorithm']
