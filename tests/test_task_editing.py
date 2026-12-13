"""Editing the task files must affect real environments, learners and evaluation."""
import contextlib
from dataclasses import replace
import io
import tempfile
from pathlib import Path
from unittest import mock
import unittest
import numpy as np
import torch
import flashgame_rl
from configs.schema import PQNConfig
from envs.registry import resolve_config


class TaskEditingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_stork_state_and_reward_edits_reach_train_save_and_evaluate(self):
        from envs.walk_the_stork import state, reward
        from training.trainers.on_policy import train
        config = resolve_config('walk-the-stork', max_episode_steps=3, eval_max_steps=3)
        def custom_reward(terminated, config, *, state=None, actions=None, dtype=None):
            self.assertIsNotNone(state); self.assertIsNotNone(actions)
            return torch.full(terminated.shape, .5, device=terminated.device, dtype=dtype or torch.float32)
        with mock.patch.object(state,'FEATURES',('(b+180)/360','v/divisor')), mock.patch.object(reward,'frame_reward',side_effect=custom_reward):
            env = flashgame_rl.make('walk-the-stork')
            try:
                obs,_=env.reset(seed=1)
                self.assertEqual(env.observation_space.shape,(2,))
                self.assertEqual(obs.shape,(2,))
                self.assertEqual(env.step(1)[1],.5)
            finally: env.close()
            with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
                output=Path(temporary)/'run'
                learner=PQNConfig(hidden_size=8,num_envs=2,num_steps=4,num_minibatches=2,update_epochs=1,seed=1)
                result=train(learner,config,8,output,'training','cpu',baseline_episodes=1)
                checkpoint=torch.load(output/'final.pt',weights_only=False)
                self.assertEqual(checkpoint['config']['observation_dim'],2)
                self.assertEqual(checkpoint['model_state_dict']['linear.1.weight'].shape[1],2)
                self.assertEqual(result['final_eval']['ep_return'],1.5)

    def test_struggling_selected_groups_keep_the_same_physics_and_rewards(self):
        from envs.struggling import state
        actions=[1,1,0,1]
        baseline=flashgame_rl.make_tensor_env('struggling',1,seed=27)
        reference=[]
        try:
            baseline.reset(seed=27)
            for action in actions:
                r=baseline.step(torch.tensor([action]))
                reference.append((r.obs.clone(),r.rewards.clone()))
        finally: baseline.close()
        with mock.patch.object(state,'SCALARS',('(y-365)/365','dy/45')), mock.patch.object(state,'GROUPS',('scalars','mode')):
            env=flashgame_rl.make_tensor_env('struggling',1,seed=27)
            try:
                self.assertEqual(env.observation_dim,7)
                self.assertEqual(env.reset(seed=27).shape,(1,7))
                for action,(obs,reward) in zip(actions,reference):
                    r=env.step(torch.tensor([action]))
                    torch.testing.assert_close(r.obs,torch.cat((obs[:,:2],obs[:,11:16]),-1),rtol=0,atol=0)
                    torch.testing.assert_close(r.rewards,reward,rtol=0,atol=0)
            finally: env.close()

    def test_qwop_projection_does_not_change_rewards_or_terminal_observation(self):
        from envs.qwop.html import state
        config=resolve_config('qwop',task='completion_time',qwop_completion_horizon=3,max_episode_steps=3,
                              eval_max_steps=3,qwop_workers=1,qwop_worker_mode='thread')
        baseline=flashgame_rl.make_tensor_env('qwop',1,config=replace(config,qwop_observation_features=state.NATIVE_FEATURES),autoreset=False)
        rows=[]
        try:
            baseline.reset(seed=27)
            for action in (0,1,5):
                r=baseline.step(torch.tensor([action]));rows.append(r)
        finally: baseline.close()
        names=('QDown','torso.vx/20','torso.x/1000','frame/(limit or 7500)')
        indices=[state.NATIVE_FEATURES.index(name) for name in names]
        with mock.patch.object(state,'FEATURES',names):
            vector=flashgame_rl.make_vector('qwop',1,config=config)
            try:
                self.assertEqual(vector.single_observation_space.shape,(4,))
                vector.reset(seed=27)
                for action,reference in zip((0,1,5),rows):
                    obs,reward,term,trunc,info=vector.step(np.array([action]))
                    self.assertEqual(float(reward[0]),float(reference.rewards[0]))
                self.assertTrue(term[0]);self.assertFalse(trunc[0])
                np.testing.assert_array_equal(info['final_obs'],rows[-1].final_obs[:,indices].numpy())
                self.assertEqual(obs.shape,(1,4))
            finally: vector.close()

    def test_qwop_derived_features_and_scaling_have_one_editing_location(self):
        from envs.qwop.html import state
        native=torch.zeros(2,288);native[:,5]=3.;native[:,6]=4.
        def derive(x): return {'torso.speed':(x[:,5].square()+x[:,6].square()).sqrt()}
        with mock.patch.object(state,'FEATURES',('torso.speed','QDown')), mock.patch.object(state,'SCALES',{'torso.speed':2.}), mock.patch.object(state,'derived_features',side_effect=derive):
            encoded=state.encode(native)
            torch.testing.assert_close(encoded,torch.tensor([[10.,0.],[10.,0.]]),rtol=0,atol=0)
            self.assertEqual(state.observation_dim(),2)

    def test_existing_wrapper_exports_resolve_to_central_reward_formulas(self):
        from envs.qwop.html import reward
        from envs.qwop.html.reward import completion_distance_episode_target as episode_target
        from envs.qwop.html.reward import bounded_frame_reward as frame_reward
        self.assertIs(episode_target,reward.completion_distance_episode_target)
        self.assertIs(frame_reward,reward.bounded_frame_reward)
        with mock.patch.object(reward,'BOUNDED_CLEAN_BONUS',170.):
            result=frame_reward(torch.tensor([0.]),torch.tensor([0.]),torch.tensor([True]),torch.tensor([True]))
            self.assertAlmostEqual(float(result[0]),(170-.01)/170,places=6)
