"""Evaluation-controlled DuckLL stages with rehearsal and strict sweep checks."""
import numpy as np
from envs.pikachu_volleyball.duckll import DuckLLBatch
from games.pikachu_volleyball.runtime import NodeSimulator

VIDEO_ORDER=('L0','L3','L1','L7','L6','L2','L5','L4','L10','L9','L8','L10+serve','L8+serve')


def checked_rows(evaluation, profiles=VIDEO_ORDER, per_profile=20, *, side='right'):
    if side not in ('left','right'):raise ValueError('Expected a fixed learner court')
    if evaluation.get('winning_score')!=15 or per_profile%2:
        raise ValueError('Expected full15-point matches and balanced initial serves')
    rows=evaluation.get('episodes',[])
    if len(rows)!=len(profiles)*per_profile:
        raise ValueError('Incomplete DuckLL evaluation')
    if set(r.get('opponent') for r in rows)!=set(profiles):
        raise ValueError('Wrong DuckLL profile coverage')
    for row in rows:
        if (row.get('side')!=side or row.get('initial_serve') not in ('left','right') or
                any(type(row.get(k)) is not bool for k in ('win','loss','timeout','completed')) or
                sum(row[k] for k in ('win','loss','timeout'))!=1 or
                row['completed']!=(row['win'] or row['loss'])):
            raise ValueError('Invalid match outcome or learner court')
        if row['win'] and (row.get('points_for')!=15 or not 0<=row.get('points_against',-1)<15):
            raise ValueError('A win must reach15 points')
    for profile in profiles:
        selected=[r for r in rows if r['opponent']==profile]
        if (len(selected)!=per_profile or
                any(sum(r['initial_serve']==side for r in selected)!=per_profile//2 for side in ('left','right'))):
            raise ValueError('Unbalanced per-profile initial serves')
        aggregate=evaluation['by_opponent'][profile]
        if aggregate['matches']!=per_profile or any(
                aggregate[k]!=sum(r[{'wins':'win','losses':'loss','timeouts':'timeout'}[k]] for r in selected) for k in ('wins','losses','timeouts')):
            raise ValueError('Per-profile summary does not match episodes')
    if evaluation.get('matches')!=len(rows) or any(
            evaluation.get(k)!=sum(r[{'wins':'win','losses':'loss','timeouts':'timeout'}[k]] for r in rows) for k in ('wins','losses','timeouts')):
        raise ValueError('Overall summary does not match episodes')
    return rows


def full_sweep(evaluation, *, side='right'):
    rows=checked_rows(evaluation,side=side)
    return all(r['win'] and not r['loss'] and not r['timeout'] and r['completed'] for r in rows)


class MasteryDuckLLBatch(DuckLLBatch):
    def __init__(self, config, num_envs, device, *, seed, settings):
        if (config.opponent!='duckll13' or config.learner_side!='right' or
                config.eval_learner_side!='right' or config.duckll_sampling!='uniform' or
                config.duckll_match_training or config.frame_penalty or config.own_court_penalty):
            raise ValueError('Mastery study requires right-only sparse-reward DuckLL rallies')
        self.settings=dict(settings)
        if tuple(settings['order'])!=VIDEO_ORDER or settings['pass_wins']!=13 or settings['pass_streak']!=2:
            raise ValueError('Unexpected stage definition')
        if not 0<settings['current_probability']<1:
            raise ValueError('Stage and rehearsal both need nonzero probability')
        for key,limit in [('ball_jitter',12),('player_jitter',4)]:
            if type(settings[key]) is not int or not 0<=settings[key]<=limit:
                raise ValueError('Invalid start jitter')
        self.stage_index=0;self.stage_streak=0;self.passed=[];self.stage_history=[]
        self.evaluation_rates={p:0. for p in VIDEO_ORDER}
        super().__init__(config,num_envs,device,seed=seed)
        # Own a dedicated training variant; the ordinary DuckLL backend is unchanged.
        self.runtime.close()
        self.runtime=NodeSimulator(num_envs,config.max_rally_frames,
            module='duckll_mastery_rallies.mjs',options={k:settings[k] for k in ('ball_jitter','player_jitter')})

    def _weighted_profile(self, profiles):
        weights=np.asarray([.05+(1-self.evaluation_rates[p])**2 for p in profiles])
        return str(self.rng.choice(profiles,p=weights/weights.sum()))

    def _choose_profile(self, side=None):
        if len(self.passed)==len(VIDEO_ORDER):
            return self._weighted_profile(list(VIDEO_ORDER))
        current=VIDEO_ORDER[self.stage_index]
        if not self.stage_index or self.rng.random()<self.settings['current_probability']:
            return current
        return self._weighted_profile(list(VIDEO_ORDER[:self.stage_index]))

    def on_evaluation(self, evaluation, *, global_step):
        rows=checked_rows(evaluation,side=self.config.learner_side)
        self.evaluation_rates={p:sum(r['win'] for r in rows if r['opponent']==p)/20 for p in VIDEO_ORDER}
        current=VIDEO_ORDER[self.stage_index]
        if len(self.passed)<len(VIDEO_ORDER):
            selected=[r for r in rows if r['opponent']==current]
            passed=sum(r['win'] for r in selected)>=self.settings['pass_wins'] and not any(r['timeout'] for r in selected)
            self.stage_streak=self.stage_streak+1 if passed else 0
            if self.stage_streak>=self.settings['pass_streak']:
                self.passed.append(current);self.stage_streak=0
                self.stage_index=min(self.stage_index+1,len(VIDEO_ORDER)-1)
                self.stage_history.append(dict(global_step=int(global_step),passed=current,next=VIDEO_ORDER[self.stage_index]))
        return dict(global_step=int(global_step),stage=VIDEO_ORDER[self.stage_index],
            stage_streak=self.stage_streak,passed_stages=list(self.passed),
            all_stage_gates_passed=len(self.passed)==len(VIDEO_ORDER),
            swept_profiles=[p for p in VIDEO_ORDER if self.evaluation_rates[p]==1.],
            evaluation_win_rates=dict(self.evaluation_rates),permanent_exclusion=False)

    def training_metadata(self):
        value=super().training_metadata()
        value.update(profile_sampling='eval_curriculum_rehearsal',
            start_distribution=dict(mode='original_serve_bounded_jitter',
                ball_x_radius=self.settings['ball_jitter'],player_x_radius=self.settings['player_jitter'],
                full_court_random_x=False,balanced_initial_serve=True),
            evaluation_curriculum=dict(order=list(VIDEO_ORDER),stage=VIDEO_ORDER[self.stage_index],
                passed_stages=list(self.passed),stage_streak=self.stage_streak,
                current_probability=self.settings['current_probability'],history=list(self.stage_history),
                evaluation_win_rates=dict(self.evaluation_rates),permanent_exclusion=False))
        return value
