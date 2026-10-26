"""Device-native DuckLL rallies with the same evaluation-controlled stage gates."""
import torch
from envs.interfaces import StepBatch
from envs.pikachu_volleyball.mastery import VIDEO_ORDER,MasteryDuckLLBatch
from games.pikachu_volleyball.duckll_cuda_simulator import DuckLLCudaSimulator


class CudaMasteryDuckLLBatch:
    def __init__(self,config,num_envs,device,*,seed,settings,autoreset=True):
        config.validate()
        if (config.backend!='cuda' or config.opponent!='duckll13' or
                config.learner_side not in ('left','right') or config.eval_learner_side!=config.learner_side or
                config.duckll_match_training or config.frame_penalty or config.own_court_penalty):
            raise ValueError('CUDA mastery requires one fixed court and sparse-reward DuckLL rallies')
        gate=(settings['pass_wins'],settings['pass_streak'])
        if (tuple(settings['order'])!=VIDEO_ORDER or gate not in ((13,2),(2,1)) or
                settings['ball_jitter']!=12 or settings['player_jitter']!=4 or
                not 0<settings['current_probability']<1):raise ValueError('Unexpected mastery definition')
        self.config,self.num_envs,self.settings=config,num_envs,dict(settings)
        self.physics=DuckLLCudaSimulator(num_envs,device,side=int(config.learner_side=='right'),limit=config.max_rally_frames,autoreset=autoreset,jitter=True)
        self.device=self.physics.device;self.closed=False;self.autoreset=autoreset
        self._ended=False
        self.generator=torch.Generator(device=self.device).manual_seed(torch.initial_seed() if seed is None else seed)
        self.stage_index=0;self.stage_streak=0;self.passed=[];self.stage_history=[]
        self.profiles=[f'L{i}' for i in range(11)]+['L10+serve','L8+serve']
        self.evaluation_rates={p:0. for p in VIDEO_ORDER}
        self.targeted_repair=bool(settings.get('targeted_repair',False))
        self.repair_target=None;self.repair_history=[]
        self._sampling_weights()

    @property
    def raw_observations(self):return self.physics.raw

    def _sampling_weights(self):
        weights={p:0. for p in self.profiles}
        if self.targeted_repair and len(self.passed)==13:
            pool=[];mass=0.;weights[self.repair_target or VIDEO_ORDER[self.stage_index]]=1.
        elif len(self.passed)==13:pool=list(VIDEO_ORDER);mass=1.
        elif not self.stage_index:pool=[];mass=0.;weights[VIDEO_ORDER[0]]=1.
        else:
            mass=1-self.settings['current_probability'];pool=list(VIDEO_ORDER[:self.stage_index])
            weights[VIDEO_ORDER[self.stage_index]]=self.settings['current_probability']
        raw={p:.05+(1-self.evaluation_rates[p])**2 for p in pool}
        for p in pool:weights[p]=mass*raw[p]/sum(raw.values())
        self.weights=torch.tensor([weights[p] for p in self.profiles],device=self.device)

    def _choose(self):return torch.multinomial(self.weights,self.num_envs,replacement=True,generator=self.generator)

    def reset(self,*,seed=None,options=None):
        if self.closed:raise RuntimeError('Environment is closed')
        if options:raise ValueError('Custom starts are not supported')
        if seed is not None:self.generator.manual_seed(seed)
        self._ended=False
        seeds=torch.randint(1,2**32,(self.num_envs,),device=self.device,generator=self.generator)
        return self.physics.reset(seeds,self._choose())

    @torch.no_grad()
    def step(self,actions,*,active_mask=None):
        if self.closed:raise RuntimeError('Environment is closed')
        if not self.autoreset and self._ended:raise RuntimeError('Reset before stepping an ended environment')
        if active_mask is not None:raise ValueError('Active masks are unsupported')
        if actions.shape!=(self.num_envs,) or actions.dtype!=torch.int64:raise ValueError('Expected one int64 action per world')
        torch._assert_async(((actions>=0)&(actions<18)).all(),'Actions are0..17')
        obs,final,rewards,flags,frames,events=self.physics.step(actions,self._choose())
        done,won,timeout=flags.unbind(1)
        if not self.autoreset:self._ended=bool(done.any())
        out=StepBatch.from_transition(obs=obs,rewards=rewards,terminated=done,
            truncated=torch.zeros_like(done),final_obs=final,episode_frames=frames,
            episode_returns=rewards,episode_success=won,episode_score=won.float(),
            transition_frames=torch.ones_like(frames))
        out.task_timeouts=timeout
        return out

    def on_evaluation(self,evaluation,*,global_step):
        if self.targeted_repair and len(self.passed)==13:
            from envs.pikachu_volleyball.mastery import checked_rows
            rows=checked_rows(evaluation,side=self.config.learner_side)
            self.evaluation_rates={p:sum(r['win'] for r in rows if r['opponent']==p)/20 for p in VIDEO_ORDER}
            failed=[p for p in VIDEO_ORDER if self.evaluation_rates[p]<1.]
            self.repair_target=failed[0] if failed else None
            if self.repair_target:
                self.repair_history.append(dict(global_step=int(global_step),event='started',target=self.repair_target,failed_profiles=failed))
            self._sampling_weights()
            return dict(global_step=int(global_step),all_stage_gates_passed=True,failed_profiles=failed,
                repair_target=self.repair_target,training_reset_required=bool(self.repair_target))
        value=MasteryDuckLLBatch.on_evaluation(self,evaluation,global_step=global_step)
        self._sampling_weights()
        return value

    def on_repair_evaluation(self,evaluation,*,global_step):
        from envs.pikachu_volleyball.evaluate_cuda import stage_pair_passed
        if not self.targeted_repair or not self.repair_target or len(self.passed)!=13:
            raise ValueError('No active repair target')
        target=self.repair_target;passed=stage_pair_passed(evaluation,target,side=self.config.learner_side)
        if passed:
            self.repair_history.append(dict(global_step=int(global_step),event='passed',target=target))
            self.repair_target=None
        self._sampling_weights()
        return dict(global_step=int(global_step),evaluated_stage=target,passed=passed,
            repair_target=self.repair_target,reevaluate_full_now=passed)

    def on_stage_evaluation(self,evaluation,*,global_step):
        from envs.pikachu_volleyball.evaluate_cuda import stage_pair_passed
        if (self.settings['pass_wins'],self.settings['pass_streak'])!=(2,1) or len(self.passed)==13:
            raise ValueError('Two-serve gate requires an unfinished2/2 stage curriculum')
        current=VIDEO_ORDER[self.stage_index];passed=stage_pair_passed(evaluation,current,side=self.config.learner_side)
        self.evaluation_rates[current]=evaluation['wins']/2
        if passed:
            self.passed.append(current);self.stage_index=min(self.stage_index+1,12)
            self.stage_history.append(dict(global_step=int(global_step),passed=current,next=VIDEO_ORDER[self.stage_index],
                gate='two15-point wins, one per initial serve'))
        self.stage_streak=0;self._sampling_weights()
        return dict(global_step=int(global_step),evaluated_stage=current,passed=passed,stage=VIDEO_ORDER[self.stage_index],
            passed_stages=list(self.passed),all_stage_gates_passed=len(self.passed)==13)

    def training_metadata(self):
        return dict(backend='cuda',mode='duckll13',physical_worlds=self.num_envs,learner_streams=self.num_envs,
            learner_side=self.config.learner_side,profile_sampling='eval_curriculum_rehearsal',
            start_distribution=dict(mode='original_serve_bounded_jitter',ball_x_radius=12,player_x_radius=4,
                full_court_random_x=False,balanced_initial_serve=True),
            reward_definition=dict(win=1,loss=-1,timeout=-1,frame_penalty=0,own_court_penalty=0),
            evaluation_curriculum=dict(order=list(VIDEO_ORDER),stage=VIDEO_ORDER[self.stage_index],
                passed_stages=list(self.passed),stage_streak=self.stage_streak,
                current_probability=self.settings['current_probability'],history=list(self.stage_history),
                phase='repair' if self.repair_target else ('full_evaluation' if len(self.passed)==13 else 'stages'),
                targeted_repair=self.targeted_repair,repair_target=self.repair_target,repair_history=list(self.repair_history),
                evaluation_win_rates=dict(self.evaluation_rates),permanent_exclusion=False))

    def close(self):self.closed=True;self.physics.state=None;self.physics.raw=None
