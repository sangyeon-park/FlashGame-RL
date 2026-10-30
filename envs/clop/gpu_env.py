"""Common learner contract for the experimental complete Nape CUDA backend."""
import torch

from envs.interfaces import BatchEnvironment,StepBatch
from games.clop.gpu_runtime import GpuNape


class CudaClopBatch(BatchEnvironment):
    action_dim,observation_dim=16,358

    def __init__(self,config,num_envs,device,*,seed=None,autoreset=True):
        config.validate()
        self.config,self.num_envs,self.device=config,num_envs,torch.device(device)
        self.closed,self.autoreset=False,autoreset
        compute=self.device if self.device.type=='cuda' else torch.device('cuda:0')
        self.engine=GpuNape(num_envs,compute,limit=config.max_episode_steps)
        self.initial=self.engine.output[:,:358].clone()
        self.fresh=True
        self.episodes=self.successes=0
        self.max_training_distance=0.
        self.pending_reset=torch.zeros(num_envs,dtype=torch.bool,device=compute)

    def reset(self,*,seed=None,options=None):
        if self.closed:raise RuntimeError('CLOP environment is closed')
        if options:raise ValueError('CLOP starts from the original initial world only')
        self.pending_reset.zero_()
        if self.fresh:self.fresh=False;return self.initial.to(self.device).clone()
        return self.engine.reset().to(self.device)

    def step(self,actions,*,active_mask=None):
        if self.closed:raise RuntimeError('CLOP environment is closed')
        compute=self.engine.device
        actions=torch.as_tensor(actions,device=compute)
        if (actions.shape!=(self.num_envs,) or actions.dtype not in (torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8)
                or bool(((actions<0)|(actions>15)).any())):raise ValueError('Expected integer CLOP key masks 0..15')
        active=torch.ones(self.num_envs,dtype=torch.bool,device=compute) if active_mask is None else torch.as_tensor(active_mask,device=compute)
        if active.shape!=(self.num_envs,) or bool(((active!=0)&(active!=1)).any()):raise ValueError('Invalid CLOP active mask')
        active=active.bool()
        if bool((active&self.pending_reset).any()):raise RuntimeError('Step after terminal state requires reset')
        out=self.engine.step(actions,active).clone()
        final,stats=out[:,:358].clone(),out[:,358:].clone()
        # Frozen rows retain physical and episode state but emit no transition.
        stats[~active,0:3]=0
        terminated,truncated=stats[:,1]!=0,stats[:,2]!=0
        done=terminated|truncated
        obs=final.clone()
        if self.autoreset:
            if bool(done.any()):obs[done]=self.engine.reset(done)[done]
        else:self.pending_reset|=done
        self.episodes+=int(done.sum());self.successes+=int((done&(stats[:,7]!=0)).sum())
        self.max_training_distance=max(self.max_training_distance,float(stats[:,5].max()))
        def target(x):return x.to(self.device)
        result=StepBatch.from_transition(obs=target(obs),rewards=target(stats[:,0]),terminated=target(terminated),truncated=target(truncated),
            final_obs=target(final),episode_frames=target(stats[:,3].long()),episode_returns=target(stats[:,4]),
            episode_success=target(stats[:,7]!=0),episode_score=target(stats[:,6]),transition_frames=target(active.long()))
        result.episode_distance=result.episode_q=target(stats[:,5]);result.velocity=target(stats[:,8])
        return result

    def training_metadata(self):
        return dict(backend='cuda-nape',physics='original-source Nape bytecode executed on CUDA',experimental=True,
            gpu_environment_scope='collision, fluid, all constraints, integration, callbacks, controls, reward and observations',
            cpu_scope='initial scene construction, uploads and instruction-completion polling only',
            cuda_device=str(self.engine.device),worker_count=0,worker_pids=[],game_clock_hz=60,physics_substeps=8,physics_dt=1/480,
            cuda_block_size=self.engine.block_size,
            flixel_elapsed_seconds_per_update=.016,episodes=self.episodes,successes=self.successes,
            max_training_distance_units=self.max_training_distance,program_sha256=self.engine.meta['sourceSha256'],
            generated_sha256=self.engine.meta.get('generated_sha256'),
            last_gpu_step=self.engine.last_timing)

    def close(self):
        if self.closed:return
        self.closed=True
        self.engine=None
