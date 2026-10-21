"""Shared tensor, scalar and vector adapters; one backend per game."""
import torch
from envs.interfaces import BatchEnvironment
import numpy as np
import gymnasium as gym
from gymnasium.vector import VectorEnv, AutoresetMode
from gymnasium.vector.utils import batch_space

# === Tensor batch API ===
class TensorEnv(BatchEnvironment):
    def bootstrap_termination(self,result):
        return self.backend.bootstrap_termination(result)
    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        from envs.registry import game_definition
        self.config, self.num_envs, self.device = config, num_envs, torch.device(device)
        self.autoreset, self.closed, self._seed = autoreset, False, seed
        self._validate_seed(seed)
        definition = game_definition(config.game)
        self.observation_dim, self.action_dim = definition.dimensions(config)
        self.observation_space, self.action_space = definition.spaces(config)
        self.backend = definition.create_batch(config, num_envs, device, seed=seed, autoreset=autoreset)
        if not isinstance(self.backend, BatchEnvironment):
            if hasattr(self.backend, 'close'): self.backend.close()
            raise TypeError('create_batch must return a BatchEnvironment')
        self.raw = getattr(self.backend, 'raw', self.backend)
        self.dtype = getattr(self.raw, 'dtype', torch.float64)

    @staticmethod
    def _validate_seed(seed):
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError('seed must be a nonnegative integer')

    def __getattr__(self, name): return getattr(self.raw, name)

    def reset(self, *, seed=None, options=None):
        if self.closed: raise RuntimeError('Environment is closed')
        self._validate_seed(seed)
        if seed is not None: self._seed = seed
        return self.backend.reset(seed=seed, options=options)

    def step(self, actions, *, active_mask=None):
        if self.closed: raise RuntimeError('Environment is closed')
        actions = torch.as_tensor(actions, device=self.device)
        from gymnasium.spaces import Discrete, Box
        shape = (self.num_envs, *self.action_space.shape)
        if actions.shape != shape:
            raise ValueError(f'Actions must have shape {shape}')
        if isinstance(self.action_space, Discrete) and actions.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError('Discrete actions must be integer tensors')
        if isinstance(self.action_space, Box) and not actions.is_floating_point():
            raise ValueError('Box actions must be floating-point tensors')
        if active_mask is not None and torch.as_tensor(active_mask).shape != (self.num_envs,):
            raise ValueError('active_mask must have shape (num_envs,)')
        return self.backend.step(actions, active_mask=active_mask)

    def final_observations(self, result): return self.backend.final_observations(result)

    def close(self):
        if self.closed: return
        self.closed = True
        self.backend.close()


# === NumPy / Gymnasium APIs ===
def spaces_for(config):
    from envs.registry import game_definition
    return game_definition(config.game).spaces(config)

def array(tensor):return tensor.detach().cpu().numpy().copy()

def batch_info(core,result):
    done=array(result.terminated|result.truncated)
    info={}
    for name in ('episode_frames','episode_safe_frames','episode_returns','episode_distance','episode_score','episode_success','transition_frames','first_100m_frame'):
        value=getattr(result,name,None)
        if value is not None:info[name]=array(value)
    timeout=getattr(result,'task_timeouts',None)
    reasons=np.full(core.num_envs,'',dtype=object)
    reasons[array(result.truncated)]='external_limit'
    reasons[array(result.terminated)]='game_end'
    if result.episode_success is not None:reasons[array(result.episode_success)&done]='success'
    if timeout is not None:reasons[array(timeout)]='task_timeout'
    info['termination_reason']=reasons
    if done.any():
        info['final_obs']=array(core.final_observations(result))
        info['_final_obs']=done
        info['final_info']={k:v.copy() for k,v in info.items() if k not in ('final_obs','_final_obs')}
        info['_final_info']=done.copy()
    return info

class GameEnv(gym.Env):
    metadata={'render_modes':[],'render_fps':30}
    render_mode=None

    def __init__(self,config):
        self.config=config;self.core=None;self._ended=False;self._closed=False
        self.observation_space,self.action_space=spaces_for(config)
        from envs.registry import game_spec
        self.metadata=dict(self.metadata,render_fps=game_spec(config.game).render_fps)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if options:raise ValueError('State-based reset does not support custom start states')
        if self._closed:raise RuntimeError('Environment is closed')
        if self.core is None:
            from envs.registry import make_tensor_env
            self.core=make_tensor_env(self.config.game,config=self.config,seed=self.np_random_seed,autoreset=False)
        self._ended=False
        obs=self.core.reset(seed=seed)
        return array(obs)[0],{}

    def step(self,action):
        if self.core is None or self._ended:raise gym.error.ResetNeeded('Call reset before stepping an ended environment')
        if not self.action_space.contains(action):raise ValueError('Action is outside action_space')
        result=self.core.step(np.asarray([action],dtype=self.action_space.dtype))
        terminated=bool(result.terminated[0]);truncated=bool(result.truncated[0]);self._ended=terminated or truncated
        info=batch_info(self.core,result)
        single={k:v[0] for k,v in info.items() if k not in ('final_info','_final_info','final_obs','_final_obs')}
        obs=self.core.final_observations(result) if self._ended else result.obs
        return array(obs)[0],float(result.rewards[0]),terminated,truncated,single

    def close(self):
        if self._closed:return
        self._closed=True
        if self.core is not None:self.core.close()

class GameVectorEnv(VectorEnv):
    metadata={'render_modes':[],'render_fps':30,'autoreset_mode':AutoresetMode.SAME_STEP}
    render_mode=None

    def __init__(self,core):
        self.core=core;self.num_envs=core.num_envs
        self.single_observation_space,self.single_action_space=spaces_for(core.config)
        self.observation_space=batch_space(self.single_observation_space,self.num_envs)
        self.action_space=batch_space(self.single_action_space,self.num_envs)
        from envs.registry import game_spec
        self.metadata=dict(self.metadata,render_fps=game_spec(core.config.game).render_fps)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed,options=options)
        return array(self.core.reset(seed=seed,options=options)),{}

    def step(self,actions):
        actions=np.asarray(actions)
        if not self.action_space.contains(actions):raise ValueError('Actions are outside batched action_space')
        result=self.core.step(actions)
        return array(result.obs),array(result.rewards),array(result.terminated),array(result.truncated),batch_info(self.core,result)

    def close_extras(self,**kwargs):self.core.close()

