"""Optional CUDA physics and opponent inference; CPU Node remains the default."""
import copy

import torch

from envs.interfaces import BatchEnvironment, StepBatch
from games.pikachu_volleyball.cuda_simulator import CudaSimulator


class CudaOpponentPool:
    """Keep selected snapshots alive until their rallies end, even after eviction.

    Refresh/prune at rollout boundaries only; no per-frame host-side row routing.
    Each frozen model processes a fixed batch, with its rows selected on device.
    """
    def __init__(self, config, device, generator):
        self.config,self.device,self.generator = config,device,generator
        self.models,self.history = {},[]
        self.latest,self.generation = None,-1
        self.assignments = None

    def update(self, model, iteration):
        if self.config.opponent != 'league': return
        if self.latest is not None and iteration%self.config.snapshot_interval: return
        frozen = copy.deepcopy(model).to(self.device).eval().requires_grad_(False)
        self.generation,self.latest = iteration,iteration
        self.models[iteration] = frozen
        self.history = (self.history+[iteration])[-self.config.pool_size:]
        # A single metadata copy at a snapshot boundary; rollout data stay on GPU.
        active = set() if self.assignments is None else set(self.assignments.cpu().tolist())
        keep = active|set(self.history)
        self.models = {key:value for key,value in self.models.items() if key in keep}

    def choose(self, mask):
        n = len(mask)
        if self.assignments is None:
            self.assignments = torch.full((n,),-1,dtype=torch.long,device=self.device)
        if self.config.opponent != 'league' or self.latest is None: return
        samples = torch.rand((n,2),device=self.device,generator=self.generator)
        history = self.history[:-1] or self.history
        candidates = torch.tensor(history,device=self.device)
        selected = candidates[(samples[:,1]*len(history)).long()]
        selected = torch.where(samples[:,0]<self.config.builtin_probability+self.config.latest_probability,self.latest,selected)
        selected = torch.where(samples[:,0]<self.config.builtin_probability,-1,selected)
        self.assignments = torch.where(mask,selected,self.assignments)

    @torch.no_grad()
    def actions(self, observations):
        n = len(observations)
        if self.config.opponent == 'random':
            return torch.randint(18,(n,),device=self.device,generator=self.generator)
        result = torch.full((n,),-1,dtype=torch.long,device=self.device)
        if self.config.opponent == 'league':
            samples = torch.rand(n,device=self.device,generator=self.generator)
            for key,model in self.models.items():
                probabilities = model(observations).double().softmax(-1)
                actions = (probabilities.cumsum(-1)<samples[:,None]).sum(-1).clamp_max(17)
                result = torch.where(self.assignments==key,actions,result)
        return result

    def metadata(self):
        return dict(mode=self.config.opponent,generation=self.generation,
                    policy_attached=self.latest is not None,pool_size=len(self.history),
                    retained_active_policies=len(self.models),builtin_probability=self.config.builtin_probability,
                    latest_probability=self.config.latest_probability)


class PikachuCudaBatch(BatchEnvironment):
    observation_dim,action_dim = 36,18
    fixed_transition_frames = 1

    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        config.validate()
        self.config,self.num_envs,self.closed = config,num_envs,False
        self.streams = 2 if config.opponent=='current_selfplay' else 1
        if num_envs%self.streams: raise ValueError('current_selfplay requires an even number of learner streams')
        self.physics = CudaSimulator(num_envs//self.streams,device,streams=self.streams,
            limit=config.max_rally_frames,autoreset=autoreset,learner_side=config.learner_side,
            serve=config.serve,jitter=config.initial_jitter,random_ball_x=config.random_ball_x)
        self.device,self.autoreset = self.physics.device,autoreset
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(torch.initial_seed() if seed is None else seed)
        self.pool = CudaOpponentPool(config,self.device,self.generator)
        self._initialized,self._ended,self.iteration = False,False,0

    @property
    def raw_observations(self): return self.physics.raw

    def reset(self, *, seed=None, options=None):
        if self.closed: raise RuntimeError('Environment is closed')
        if options: raise ValueError('Custom start states are not supported')
        if seed is not None: self.generator.manual_seed(seed)
        seeds = torch.randint(1,2**32,(self.physics.count,),device=self.device,generator=self.generator)
        obs = self.physics.reset(seeds)
        self._initialized,self._ended = True,False
        self.pool.choose(torch.ones(self.physics.count,dtype=torch.bool,device=self.device))
        return obs

    @torch.no_grad()
    def step(self, actions, *, active_mask=None):
        if self.closed: raise RuntimeError('Environment is closed')
        if not self._initialized: raise RuntimeError('Reset before stepping')
        if active_mask is not None: raise ValueError('Pikachu does not support active_mask')
        actions = torch.as_tensor(actions,device=self.device)
        if actions.shape!=(self.num_envs,) or actions.dtype not in (torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8):
            raise ValueError('Expected one integer action per learner stream')
        # Device-side assertions avoid a CPU synchronization in every frame.
        torch._assert_async(((actions>=0)&(actions<18)).all(),'Actions are 0..17')
        if not self.autoreset and self._ended:
            raise RuntimeError('Reset before stepping an ended environment')
        opponents = None if self.streams==2 else self.pool.actions(self.physics.other_obs)
        obs,final,reward,flags,frames,events = self.physics.step(actions.long(),opponents)
        done,won,timeout = flags.unbind(1)
        if not self.autoreset:
            self._ended = bool(done.any())
        elif self.streams==1:
            self.pool.choose(done)
        result = StepBatch.from_transition(obs=obs,rewards=reward,terminated=done,
            truncated=torch.zeros_like(done),final_obs=final,episode_frames=frames,
            episode_returns=reward,episode_success=won,episode_score=won.float(),
            transition_frames=torch.ones_like(frames))
        result.task_timeouts = timeout
        return result

    def update_training_policy(self, model, iteration=0):
        self.iteration = iteration
        self.pool.update(model,iteration)

    def training_metadata(self):
        return dict(self.pool.metadata(),backend='cuda',physical_worlds=self.physics.count,
                    learner_streams=self.num_envs,learners_per_world=self.streams,
                    physics_arithmetic='int32, original JS frame order',
                    rng='per-world xorshift32; GPU-local reset/opponent streams',
                    random_ball_x=self.config.random_ball_x,iteration=self.iteration,
                    observation_frame=self.config.policy_frame)

    def close(self):
        if self.closed: return
        self.closed = True
        self.pool.models.clear()
        self.pool.assignments = None
        self.physics.state = self.physics.raw = self.physics.other_obs = None
