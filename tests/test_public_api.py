"""Public Gymnasium contracts, shared batching, episode boundaries and lazy imports."""
import subprocess
import sys
import unittest
from dataclasses import replace
import numpy as np
import torch
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from gymnasium.vector import AutoresetMode
import flashgame_rl
from envs.registry import resolve_config


class PublicAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_gymnasium_registered_scalar_and_fast_vector_ids(self):
        env=gym.make('FlashGameRL/WalkTheStork-v0')
        try:
            obs,info=env.reset(seed=1)
            self.assertEqual(obs.shape,(3,));self.assertTrue(env.observation_space.contains(obs))
        finally:env.close();env.close()
        vector=gym.make_vec('FlashGameRL/Struggling-v0',num_envs=3)
        try:
            obs,info=vector.reset(seed=4)
            self.assertEqual(obs.shape,(3,167))
            self.assertEqual(vector.metadata['autoreset_mode'],AutoresetMode.SAME_STEP)
        finally:vector.close();vector.close()

    def test_three_games_pass_gymnasium_checker(self):
        for game in ('walk-the-stork','struggling','qwop'):
            with self.subTest(game=game):
                kwargs=dict(qwop_workers=1,qwop_worker_mode='thread') if game=='qwop' else {}
                env=flashgame_rl.make(game,**kwargs)
                try:check_env(env,skip_render_check=True)
                finally:env.close()

    def test_scalar_and_tensor_size_one_share_transitions_and_seed(self):
        for game,count in [('walk-the-stork',3),('struggling',2),('qwop',16)]:
            kwargs=dict(qwop_workers=1,qwop_worker_mode='thread') if game=='qwop' else {}
            scalar=flashgame_rl.make(game,**kwargs)
            tensor=flashgame_rl.make_tensor_env(game,1,autoreset=False,**kwargs)
            try:
                obs,_=scalar.reset(seed=27);batch=tensor.reset(seed=27)
                np.testing.assert_array_equal(obs,batch[0].numpy())
                for action in np.random.default_rng(73).integers(0,count,80):
                    obs,reward,term,trunc,info=scalar.step(int(action))
                    result=tensor.step(torch.tensor([int(action)]))
                    following=tensor.final_observations(result) if term or trunc else result.obs
                    np.testing.assert_array_equal(obs,following[0].numpy())
                    self.assertEqual(reward,float(result.rewards[0]))
                    self.assertEqual(term,bool(result.terminated[0]));self.assertEqual(trunc,bool(result.truncated[0]))
                    if term or trunc:
                        with self.assertRaises(gym.error.ResetNeeded):scalar.step(0)
                        scalar.reset(seed=27);tensor.reset(seed=27)
            finally:scalar.close();tensor.close()

    def test_partial_batch_autoreset_has_terminal_observation_and_mask(self):
        vector=flashgame_rl.make_vector('walk-the-stork',2)
        try:
            initial,_=vector.reset(seed=1)
            vector.core.raw.state[0,0]=81.
            obs,reward,term,trunc,info=vector.step(np.array([1,1],dtype=np.int64))
            self.assertEqual(term.tolist(),[True,False])
            self.assertEqual(info['_final_obs'].tolist(),[True,False])
            np.testing.assert_array_equal(obs[0],initial[0])
            self.assertFalse(np.array_equal(info['final_obs'][0],initial[0]))
            saved=obs.copy();saved_info=info['final_obs'].copy()
            vector.step(np.array([1,1],dtype=np.int64))
            np.testing.assert_array_equal(obs,saved)
            np.testing.assert_array_equal(info['final_obs'],saved_info)
        finally:vector.close()

    def test_qwop_intrinsic_horizon_is_terminal_and_scalar_keeps_final_state(self):
        config=resolve_config('qwop',task='completion_time',qwop_workers=1,qwop_worker_mode='thread',
                              qwop_completion_horizon=2,max_episode_steps=2,eval_max_steps=2)
        scalar=flashgame_rl.make('qwop',config=config)
        vector=flashgame_rl.make_vector('qwop',2,config=config)
        try:
            initial,_=scalar.reset(seed=1);vector.reset(seed=1)
            scalar.step(0);vector.step(np.array([0,0]))
            obs,reward,term,trunc,info=scalar.step(0)
            batch,r,t,x,i=vector.step(np.array([0,0]))
            self.assertTrue(term);self.assertFalse(trunc);self.assertEqual(info['termination_reason'],'task_timeout')
            self.assertTrue(t.all());self.assertFalse(x.any());self.assertTrue(i['_final_obs'].all())
            np.testing.assert_array_equal(obs,i['final_obs'][0])
            np.testing.assert_array_equal(initial,batch[0])
            self.assertEqual(float(scalar.core.raw._metrics[0,3]),2.)
            self.assertFalse(np.array_equal(obs,initial))
        finally:scalar.close();vector.close()

    def test_external_time_limit_is_truncation(self):
        env=gym.wrappers.TimeLimit(flashgame_rl.make('walk-the-stork'),max_episode_steps=1)
        try:
            env.reset(seed=2);_,_,term,trunc,_=env.step(1)
            self.assertFalse(term);self.assertTrue(trunc)
        finally:env.close()

    def test_qwop_active_worlds_advance_once_and_inactive_world_is_frozen(self):
        env=flashgame_rl.make_tensor_env('qwop',2,qwop_workers=1,qwop_worker_mode='thread')
        try:
            before=env.reset(seed=1).clone()
            result=env.step(torch.tensor([1,1]),active_mask=torch.tensor([True,False]))
            self.assertEqual(int(result.episode_frames[0]),1)
            self.assertEqual(result.transition_frames.tolist(),[1,0])
            self.assertEqual(float(result.rewards[1]),0.)
            torch.testing.assert_close(result.obs[1],before[1],rtol=0,atol=0)
        finally:env.close()

    def test_import_and_physics_child_do_not_load_torch(self):
        for code in ('import flashgame_rl','import games.qwop.html.runtimes.process'):
            result=subprocess.run([sys.executable,'-c',code+';import sys;assert "torch" not in sys.modules'],
                                  capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_invalid_actions_and_unknown_game_are_rejected(self):
        with self.assertRaises(ValueError):flashgame_rl.make('unknown')
        env=flashgame_rl.make('struggling')
        try:
            env.reset(seed=3)
            with self.assertRaises(ValueError):env.step(2)
        finally:env.close()
