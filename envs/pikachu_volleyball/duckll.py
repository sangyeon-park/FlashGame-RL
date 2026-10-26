"""One learner per world against pinned DuckLL opponents."""
import json
from collections import deque
import numpy as np
import torch

from envs.interfaces import StepBatch
from envs.pikachu_volleyball.env import PikachuBatch
from envs.pikachu_volleyball.state import observations, actions_to_world
from games.pikachu_volleyball.fetch import ASSETS, verify_duckll_assets
from games.pikachu_volleyball.runtime import NodeSimulator


class DuckLLBatch(PikachuBatch):
    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        config.validate()
        verify_duckll_assets()
        self.config, self.num_envs, self.device = config, num_envs, torch.device(device)
        self.autoreset, self.closed = autoreset, False
        self.rng = np.random.default_rng(seed)
        self.sides = np.zeros(num_envs, dtype=np.int64)
        self.rallies = np.zeros(num_envs, dtype=np.int64)
        self.ended = np.ones(num_envs, dtype=bool)
        self.match_scores = np.zeros((num_envs,2),dtype=np.int64)
        self.continue_ready = np.zeros(num_envs,dtype=bool)
        self.raw_observations = None
        self.episode_return = np.zeros(num_envs, dtype=np.float64)
        self.reward_frames = 0
        self.nonterminal_frames = 0
        self.own_court_frames = 0
        self.terminal_reward_sum = 0.
        self.profiles = [p['id'] for p in json.loads((ASSETS/'duckll_levels.json').read_text())['profiles']]
        # Difficulty is drawn once per physical environment, independently of
        # episode RNG; even explicit resets cannot silently change the opponent.
        self.profile_rng = np.random.default_rng(None if seed is None else int(seed)^0x4455434B)
        self.fixed_profiles = (self.profile_rng.choice(self.profiles,size=num_envs).tolist()
            if config.duckll_sampling in ('fixed_env_uniform','eval_elimination') else None)
        self.cleared_profiles = set()
        self.elimination_history = []
        self.assigned = ['']*num_envs
        self.completed = {p:dict(wins=0,losses=0,timeouts=0) for p in self.profiles}
        self.frontier = 0
        self.side_frontiers = np.zeros(2,dtype=np.int64)
        self.recent = {(p,s):deque(maxlen=100) for p in self.profiles for s in (0,1)}
        self.runtime = NodeSimulator(num_envs,config.max_rally_frames,module='duckll_rallies.mjs')

    def update_training_policy(self, model, iteration=0):
        pass  # Opponents are pinned rules, never learner model copies.

    @property
    def active_profiles(self):
        return [p for p in self.profiles if p not in self.cleared_profiles]

    @property
    def training_complete(self):
        return self.config.duckll_sampling == 'eval_elimination' and not self.active_profiles

    def on_evaluation(self, evaluation, *, global_step):
        """Remove only profiles swept in full matches on both initial serves.

        No world is reset here: incomplete training trajectories remain valid.
        Cleared assignments are replaced at their next natural rally boundary.
        """
        if self.config.duckll_sampling != 'eval_elimination':
            return None
        if evaluation.get('winning_score') != self.config.eval_winning_score:
            raise ValueError('Elimination requires evaluation with the configured winning score')
        episodes=evaluation.get('episodes',[])
        newly=[]
        for profile in self.active_profiles:
            rows=[r for r in episodes if r.get('opponent')==profile and
                  r.get('side')==self.config.learner_side]
            if (len(rows)==self.config.eval_episodes and
                    all(sum(r.get('initial_serve')==serve for r in rows)==self.config.eval_episodes//2
                        for serve in ('left','right')) and
                    all(r.get('win') is True and r.get('completed') is True and
                        r.get('timeout') is False and r.get('loss') is False for r in rows)):
                newly.append(profile)
        self.cleared_profiles.update(newly)
        update=dict(global_step=int(global_step),newly_cleared=newly,
            cleared_profiles=[p for p in self.profiles if p in self.cleared_profiles],
            active_profiles=self.active_profiles,all_cleared=self.training_complete)
        if newly:self.elimination_history.append(dict(update))
        return update

    def training_metadata(self):
        return dict(mode='duckll13',physical_worlds=self.num_envs,learner_streams=self.num_envs,
                    profile_sampling=self.config.duckll_sampling,
                    match_training=self.config.duckll_match_training,
                    match_winning_score=15 if self.config.duckll_match_training else 1,
                    learner_side=self.config.learner_side,
                    random_ball_x=self.config.random_ball_x,
                    reward_definition=dict(own_court_penalty=self.config.own_court_penalty,
                        frame_penalty=self.config.frame_penalty,
                        frame_penalty_condition='Every nonterminal physical frame, independent of ball position',
                        position='Post-action physical ball center; left x<216, right x>216; center exempt',
                        terminal='Win +1; loss/timeout -1; no court penalty on terminal frames'),
                    reward_statistics=dict(frames=self.reward_frames,
                        nonterminal_frames=self.nonterminal_frames,
                        own_court_nonterminal_frames=self.own_court_frames,
                        own_court_nonterminal_fraction=(self.own_court_frames/self.nonterminal_frames
                            if self.nonterminal_frames else None),
                        court_penalty_sum=-self.config.own_court_penalty*self.own_court_frames,
                        frame_penalty_sum=-self.config.frame_penalty*self.nonterminal_frames,
                        terminal_reward_sum=self.terminal_reward_sum),
                    fixed_profile_counts={p:self.fixed_profiles.count(p) for p in self.profiles}
                        if self.fixed_profiles is not None else None,
                    fixed_profiles=self.fixed_profiles,
                    evaluation_elimination=(dict(
                        clear_rule='Win every configured full match on both initial serves; no timeout/loss',
                        matches_per_profile=self.config.eval_episodes,
                        cleared_profiles=[p for p in self.profiles if p in self.cleared_profiles],
                        active_profiles=self.active_profiles,
                        next_draw_probabilities={p:1/len(self.active_profiles) for p in self.active_profiles},
                        pending_reassignment_count=sum(p in self.cleared_profiles for p in self.assigned),
                        all_cleared=self.training_complete,history=list(self.elimination_history))
                        if self.config.duckll_sampling=='eval_elimination' else None),
                    curriculum_frontier=self.profiles[self.frontier]
                        if self.config.duckll_sampling.startswith('curriculum') else None,
                    curriculum_frontier_by_side={name:self.profiles[int(self.side_frontiers[s])]
                        for s,name in enumerate(('left','right'))}
                        if self.config.duckll_sampling == 'curriculum_side_rehearsal' else None,
                    curriculum_recent={p:{str(s):dict(count=len(self.recent[p,s]),
                        win_rate=sum(self.recent[p,s])/len(self.recent[p,s]) if self.recent[p,s] else None)
                        for s in (0,1)} for p in self.profiles},
                    rally_outcomes={p:dict(v) for p,v in self.completed.items()})

    def _choose_profile(self, side=None):
        if self.config.duckll_sampling == 'eval_elimination':
            active=self.active_profiles
            if not active:raise RuntimeError('All DuckLL profiles cleared; stop training before collecting more data')
            return active[int(self.profile_rng.integers(len(active)))]
        if self.config.duckll_sampling == 'uniform':
            return self.profiles[int(self.rng.integers(len(self.profiles)))]
        per_side = self.config.duckll_sampling == 'curriculum_side_rehearsal'
        if per_side:
            if side not in (0,1): raise ValueError('Court is required for side curriculum')
            frontier = int(self.side_frontiers[side])
            while frontier < len(self.profiles)-1:
                records = self.recent[self.profiles[frontier],side]
                if len(records)<50 or sum(records)/len(records)<.7: break
                frontier += 1
            self.side_frontiers[side] = frontier
            # Legacy summary remains conservative: both courts reached this stage.
            self.frontier = int(self.side_frontiers.min())
        else:
            # Legacy modes keep their original joint gate and random draws.
            while self.frontier < len(self.profiles)-1:
                records = [self.recent[self.profiles[self.frontier],s] for s in (0,1)]
                if not all(len(v)>=50 and sum(v)/len(v)>=.7 for v in records): break
                self.frontier += 1
            frontier = self.frontier
        draw = self.rng.random()
        if draw < .1: return self.profiles[int(self.rng.integers(len(self.profiles)))]
        if draw < .35 and frontier:
            if self.config.duckll_sampling in ('curriculum_rehearsal','curriculum_side_rehearsal'):
                # Training outcomes only. Emphasize a regressed court while
                # keeping a nonzero rehearsal probability for mastered profiles.
                weights=[]
                for profile in self.profiles[:frontier]:
                    rates=[sum(v)/len(v) if v else 0.
                           for v in (self.recent[profile,s] for s in ((side,) if per_side else (0,1)))]
                    weights.append(.05+(1-min(rates))**2)
                probabilities=np.asarray(weights,dtype=np.float64)
                probabilities/=probabilities.sum()
                return self.profiles[int(self.rng.choice(frontier,p=probabilities))]
            return self.profiles[int(self.rng.integers(frontier))]
        return self.profiles[frontier]

    def _reset_rows(self, indices):
        if self.training_complete:
            raise RuntimeError('All DuckLL profiles cleared; no opponent remains to sample')
        self.episode_return[indices] = 0.
        continuation = indices[self.continue_ready[indices]]
        indices = indices[~self.continue_ready[indices]]
        serves = []
        for i in indices:
            count = int(self.rallies[i])
            self.sides[i] = ((count+i)%2 if self.config.learner_side == 'alternate'
                             else int(self.config.learner_side == 'right'))
            serve = self.config.serve
            serves.append(int(self.rng.integers(2)) if serve == 'random' else
                          (count//2+i//2)%2 if serve == 'alternate' else int(serve == 'right'))
            if (self.config.duckll_sampling=='eval_elimination' and
                    self.fixed_profiles[i] in self.cleared_profiles):
                self.fixed_profiles[i]=self._choose_profile(int(self.sides[i]))
            self.assigned[i] = (self.fixed_profiles[i] if self.fixed_profiles is not None
                               else self._choose_profile(int(self.sides[i])))
            self.rallies[i] += 1
        if len(indices):
            result = self.runtime.call(op='reset',indices=list(map(int,indices)),
                seeds=self.rng.integers(1,2**32,size=len(indices),dtype=np.uint64).tolist(),
                sides=self.sides[indices].tolist(),serves=list(map(int,serves)),
                profiles=[self.assigned[i] for i in indices],random_ball_x=self.config.random_ball_x)
            self.raw_observations = np.asarray(result['observations'],dtype=np.float32)
            self.match_scores[indices] = 0
        if len(continuation):
            result = self.runtime.call(op='continue',indices=list(map(int,continuation)),
                random_ball_x=self.config.random_ball_x)
            self.raw_observations = np.asarray(result['observations'],dtype=np.float32)
            self.continue_ready[continuation] = False
            self.ended[continuation] = False
        self.ended[indices] = False

    def reset(self, *, seed=None, options=None):
        self.continue_ready.fill(False)
        self.match_scores.fill(0)
        if seed is not None:
            self.frontier = 0
            self.side_frontiers.fill(0)
            for records in self.recent.values(): records.clear()
            self.completed = {p:dict(wins=0,losses=0,timeouts=0) for p in self.profiles}
        return super().reset(seed=seed,options=options)

    def _observations(self):
        return observations(self.raw_observations,self.sides)

    def step(self, actions, *, active_mask=None):
        if self.closed: raise RuntimeError('Environment is closed')
        if self.training_complete:raise RuntimeError('All DuckLL profiles cleared; training is complete')
        if active_mask is not None: raise ValueError('Pikachu does not support active_mask')
        if self.ended.any(): raise RuntimeError('Reset before stepping an ended environment')
        tensor = torch.as_tensor(actions)
        if tensor.shape != (self.num_envs,) or tensor.dtype not in (torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8):
            raise ValueError('Expected one integer action per world')
        values = tensor.detach().cpu().numpy()
        if np.any(values<0) or np.any(values>=18): raise ValueError('Actions are 0..17')
        response = self.runtime.call(op='step',actions=actions_to_world(values,self.sides).tolist())
        self.raw_observations = np.asarray(response['observations'],dtype=np.float32)
        matches = response['matches']
        done = np.array([m['done'] for m in matches],dtype=bool)
        won = np.array([m['winner']==int(s) for m,s in zip(matches,self.sides)],dtype=bool)
        timeout = np.array([m['timeout'] for m in matches],dtype=bool)
        reward = np.where(done,np.where(won,1.,-1.),0.).astype(np.float32)
        # Inspect the post-action state before any automatic reset. The net
        # center belongs to neither court; terminal +/-1 stays unmodified.
        ball_x = self.raw_observations[:,26]
        own_court = np.where(self.sides == 0, ball_x < 216, ball_x > 216) & ~done
        self.reward_frames += self.num_envs
        self.nonterminal_frames += int((~done).sum())
        self.own_court_frames += int(own_court.sum())
        self.terminal_reward_sum += float(reward[done].sum())
        reward[own_court] -= self.config.own_court_penalty
        reward[~done] -= self.config.frame_penalty
        self.episode_return += reward
        frames = np.array([m['frames'] for m in matches],dtype=np.int64)
        self.ended = done.copy()
        for i in np.flatnonzero(done):
            self.completed[self.assigned[i]]['timeouts' if timeout[i] else 'wins' if won[i] else 'losses'] += 1
            self.recent[self.assigned[i],int(self.sides[i])].append(bool(won[i]))
            if self.config.duckll_match_training and not timeout[i]:
                self.match_scores[i,matches[i]['winner']] += 1
                self.continue_ready[i] = self.match_scores[i].max() < 15
        final = self._observations()
        def t(value): return torch.from_numpy(value.copy()).to(self.device)
        result = StepBatch.from_transition(obs=t(final),rewards=t(reward),terminated=t(done),
            truncated=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device),
            final_obs=t(final),episode_frames=t(frames),episode_returns=t(self.episode_return.astype(np.float32)),
            episode_success=t(won),episode_score=t(won.astype(np.float32)),
            transition_frames=torch.ones(self.num_envs,dtype=torch.long,device=self.device))
        result.task_timeouts = t(timeout)
        if self.autoreset and done.any():
            self._reset_rows(np.flatnonzero(done))
            result.obs = t(self._observations())
        return result
