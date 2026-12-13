"""Complete finite episodes: no censored tails, padded gradients or fake frames."""

from runtime.paths import PROJECT_ROOT, resource_path
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock
import numpy as np
import torch
from configs.schema import EnvConfig, PPOConfig
from algorithms.ppo import PPOAgent
from training.trainers.complete_episodes import collect_complete_episodes, sample_valid_observations
from training.diagnostics import loss_interference


class FirstEpisodeEnv:
    dtype=torch.float64
    observation_dim=3
    action_dim=3
    engine_version='test'
    def __init__(self,*args,missing_terminal=False):
        self.lengths=torch.tensor([1,2,4,6]);self.missing_terminal=missing_terminal
        self.resets=0;self.masks=[]
    def reset(self):
        self.resets+=1;self.frames=torch.zeros(4,dtype=torch.long)
        self.executed=torch.zeros(4,dtype=torch.long)
        return torch.zeros(4,3)
    def step(self,actions,active_mask):
        mask=active_mask.clone();self.masks.append(mask)
        self.frames+=mask.long();self.executed+=mask.long()
        done=(self.frames==self.lengths)&mask
        if self.missing_terminal:done[3]=False
        truncated=done&torch.tensor([False,False,False,True])
        terminated=done&~truncated
        # Mimic native autoreset: returned obs belong to the next original start.
        obs=torch.stack((torch.arange(4),self.frames,self.executed),1).float()
        reward=torch.where(mask,-torch.ones(4)/6,torch.ones(4)*1000)
        reward[done]+=torch.tensor([-5.,1.,1.,-5.])[done]
        return SimpleNamespace(obs=obs,rewards=reward,terminated=terminated,truncated=truncated,
            final_obs=obs,transition_frames=None,episode_q=self.frames.double(),velocity=self.frames.double(),
            episode_returns=torch.where(done,torch.tensor([-1.,.5,.3,-1.]),torch.ones(4)*999),
            episode_score=self.frames.double(),episode_success=torch.tensor([False,True,True,False]))


class CompleteEpisodeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(1);np.random.seed(1)
        self.config=PPOConfig(num_envs=4,num_steps=6,num_minibatches=4,update_epochs=2,
            hidden_size=8,gamma=1.,gae_lambda=1.,ent_coef=0.,complete_episode_rollout=True)
        self.env_config=EnvConfig(.01,-20.,'divide_100','float64',6,6,1,
            game='qwop',qwop_reward_mode='completion_time',qwop_completion_horizon=6)

    def collected(self):
        agent=PPOAgent(self.config,'cpu');env=FirstEpisodeEnv()
        batch=collect_complete_episodes(agent,env,self.env_config)
        return agent,env,batch

    def test_all_first_episodes_include_failure_and_timeout_freeze_and_exact_frames(self):
        agent,env,batch=self.collected()
        self.assertEqual(batch.physical_frames,13);self.assertEqual(batch.steps,6)
        self.assertEqual(env.executed.tolist(),[1,2,4,6])
        self.assertEqual(batch.episode_batch[...,0].sum(),4)
        self.assertEqual(batch.episode_batch[...,1].sum(),2)
        self.assertEqual(agent.valid_buf.sum().item(),13)
        self.assertTrue(agent.terminated_buf[5,3])
        torch.testing.assert_close(agent.rewards_buf[~agent.valid_buf],torch.zeros(11))
        # A new full batch resets all worlds rather than retaining a survivor subset.
        collect_complete_episodes(agent,env,self.env_config)
        self.assertEqual(env.resets,2)

    def test_returns_are_exact_complete_sums_independent_of_critic_and_next_obs(self):
        agent,env,batch=self.collected()
        with torch.no_grad():
            for p in agent.model.value_head.parameters():p.fill_(1e6)
        _,returns=agent.compute_returns(torch.full((4,3),float('nan')))
        for world,length in enumerate(env.lengths):
            for t in range(int(length)):
                expected=agent.rewards_buf[t:length,world].double().sum().float()
                torch.testing.assert_close(returns[t,world],expected,rtol=0,atol=0)
        self.assertEqual(agent.rollout_terminal_coverage,1.)
        self.assertTrue(torch.isfinite(returns).all())

    def test_padded_poison_has_no_effect_on_update_vs_compact_valid_batch(self):
        agent,_,batch=self.collected();targets=agent.compute_returns(batch.next_obs)
        valid=agent.valid_buf.flatten().nonzero().flatten()
        compact=PPOAgent(replace(self.config,complete_episode_rollout=False,num_envs=1,
                                num_steps=13,num_minibatches=1),'cpu')
        agent.config=replace(agent.config,num_minibatches=1)
        compact.model.load_state_dict(copy.deepcopy(agent.model.state_dict()))
        for name in ['obs_buf','actions_buf','logprobs_buf','values_buf']:
            src=getattr(agent,name).reshape(24,-1)[valid]
            getattr(compact,name).reshape(13,-1).copy_(src)
        compact_targets=tuple(t.flatten()[valid].reshape(13,1) for t in targets)
        agent.obs_buf[~agent.valid_buf]=float('nan')
        agent.logprobs_buf[~agent.valid_buf]=float('nan')
        agent.values_buf[~agent.valid_buf]=float('nan')
        np.random.seed(9);agent.learn(targets)
        np.random.seed(9);compact.learn(compact_targets)
        for a,b in zip(agent.model.parameters(),compact.model.parameters()):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(agent.last_learning_metrics['valid_transitions'],13)
        self.assertAlmostEqual(agent.last_learning_metrics['explained_variance'],compact.last_learning_metrics['explained_variance'])

    def test_variable_minibatches_use_every_valid_sample_without_singletons(self):
        agent,_,batch=self.collected();targets=agent.compute_returns(batch.next_obs)
        sizes=[]
        original=agent.model.get_action_and_value
        def record(obs,actions=None):
            sizes.append(len(obs));return original(obs,actions)
        with mock.patch.object(agent.model,'get_action_and_value',side_effect=record):agent.learn(targets)
        self.assertEqual(sum(sizes),26);self.assertEqual(len(sizes),8)
        self.assertGreaterEqual(min(sizes),2)
        agent.obs_buf[~agent.valid_buf]=float('nan')
        subset=sample_valid_observations(agent,np.random.default_rng(4),8)
        self.assertTrue(torch.isfinite(subset).all())
        self.assertEqual(loss_interference(agent,targets,sample_size=256)['samples'],13)

    def test_unfinished_episode_is_rejected_and_invalid_settings_fail(self):
        with self.assertRaisesRegex(RuntimeError,'no censored batch'):
            collect_complete_episodes(PPOAgent(self.config,'cpu'),FirstEpisodeEnv(missing_terminal=True),self.env_config)
        for change in [dict(gamma=.99),dict(gae_lambda=.95),dict(anneal_lr=True)]:
            with self.assertRaises(ValueError):replace(self.config,**change).validate()
        for change in [dict(max_episode_steps=5),dict(qwop_action_repeat=2),dict(qwop_reward_mode='progress')]:
            with self.assertRaises(ValueError):replace(self.env_config,**change).validate_training_objective(self.config)

    def test_training_stops_after_actual_frame_target_and_completed_transfer_allows_bounded_overshoot(self):
        from training.trainers.on_policy import train
        from experiments.qwop.html.transfer import completed_source
        from envs.qwop.html.env import BEST_CRITERION
        metrics=dict(frames=6.,safe_frames=6.,q=6.,score=6.,ep_return=.5,clear_rate=1.,
            best_criterion=BEST_CRITERION,finish_time_seconds=.2,time_100m_seconds=.1,
            terminated=True,truncated=False,evaluation_episodes=1)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),\
                mock.patch('envs.qwop.html.env.VectorQWOPEnv',FirstEpisodeEnv),\
                mock.patch('envs.registry.BuiltinGame.dimensions',return_value=(3,3)),\
                mock.patch('training.trainers.on_policy.evaluate',return_value=metrics),\
                mock.patch('training.trainers.on_policy.evaluate_random_baseline',return_value=dict(evaluation_episodes=1,ep_return=-1.)):
            output=Path(temp)/'run'
            result=train(self.config,self.env_config,30,output,'test','cpu',baseline_episodes=1,
                         timestep_unit='frames',evaluation_frame_interval=13)
            self.assertEqual(result['state'],'completed')
            self.assertEqual(result['global_step'],39)
            self.assertEqual(result['physical_frames'],39)
            self.assertEqual(result['decision_steps'],39)
            self.assertEqual(result['total_timesteps'],30)
            self.assertEqual(result['total_iterations'],3)
            self.assertEqual(result['episodes'],12)
            checkpoint=completed_source(output/'best.pt')
            self.assertEqual(checkpoint['config']['complete_episode_rollout'],True)
            data=json.loads((output/'results.json').read_text())
            data.update(global_step=54,physical_frames=54,decision_steps=54)
            (output/'results.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'did not complete'):completed_source(output/'best.pt')


if __name__=='__main__':unittest.main()
