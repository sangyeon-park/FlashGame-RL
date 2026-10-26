"""Evaluation-driven permanent removal and real trainer integration."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from envs.registry import make_tensor_env,game_definition
from games.pikachu_volleyball.fetch import ASSETS


class EvalEliminationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.profiles=[p['id'] for p in json.loads((ASSETS/'duckll_levels.json').read_text())['profiles']]

    def config(self,**changes):
        values=dict(opponent='duckll13',learner_side='right',eval_learner_side='right',
            duckll_sampling='eval_elimination',random_ball_x=True,own_court_penalty=.01,
            eval_batch_profiles=True,max_rally_frames=3)
        values.update(changes)
        return PikachuConfig(**values)

    def evaluation(self,cleared=()):
        episodes=[dict(opponent=p,side='right',initial_serve=serve,win=p in cleared,
            completed=True,timeout=False,loss=p not in cleared) for p in self.profiles
            for serve in ('left','right')]
        return dict(winning_score=15,episodes=episodes,ep_return=2*len(cleared)/13-1,
            selection_score=len(cleared)/13,match_win_rate=len(cleared)/13,
            by_opponent={p:dict(win_rate=float(p in cleared)) for p in self.profiles})

    def test_requires_same_court_duckll_and_balanced_evaluation(self):
        for changes in (dict(learner_side='alternate'),dict(eval_learner_side='left'),
                dict(eval_episodes=1),dict(eval_episodes=3),dict(eval_opponent='builtin'),
                dict(opponent='random',own_court_penalty=0),dict(duckll_match_training=True)):
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.config(**changes).validate()
        self.config(eval_episodes=20).validate()

    def test_clear_requires_both_full_wins_and_excludes_timeout_or_partial_results(self):
        cfg=self.config()
        env=make_tensor_env(cfg.game,4,config=cfg,seed=6)
        try:
            env.reset(seed=6)
            e=self.evaluation(('L0','L1','L2','L3'))
            e['episodes']=[r for r in e['episodes'] if not (r['opponent']=='L1' and r['initial_serve']=='right')]
            for r in e['episodes']:
                if r['opponent']=='L2':r['initial_serve']='left'
                if r['opponent']=='L3' and r['initial_serve']=='right':r.update(timeout=True,completed=False)
            env.completed['L4']['wins']=10000  # Training wins never clear a profile.
            result=env.on_evaluation(e,global_step=4096)
            self.assertEqual(result['newly_cleared'],['L0'])
            self.assertNotIn('L0',env.active_profiles)
            env.on_evaluation(self.evaluation(),global_step=8192)
            self.assertEqual(env.cleared_profiles,{'L0'})
            self.assertEqual(len(env.elimination_history),1)
            with self.assertRaises(ValueError):env.on_evaluation(dict(winning_score=1),global_step=12288)
        finally:env.close()

    def test_no_mid_rally_reset_and_only_cleared_assignments_change_at_boundary(self):
        cfg=self.config()
        env=make_tensor_env(cfg.game,128,config=cfg,seed=6)
        try:
            env.reset(seed=6)
            actions=torch.zeros(128,dtype=torch.long)
            env.step(actions)
            original=list(env.assigned);raw=env.raw_observations.copy()
            affected=[i for i,p in enumerate(original) if p in ('L0','L7')]
            self.assertTrue(affected)
            with mock.patch.object(env.runtime,'call',wraps=env.runtime.call) as call:
                update=env.on_evaluation(self.evaluation(('L0','L7')),global_step=4096)
                call.assert_not_called()
            np.testing.assert_array_equal(env.raw_observations,raw)
            self.assertEqual(env.assigned,original)
            self.assertEqual(env.training_metadata()['evaluation_elimination']['pending_reassignment_count'],len(affected))
            env.step(actions);result=env.step(actions)
            self.assertTrue(result.terminated.all())
            for i,p in enumerate(env.assigned):
                if i in affected:self.assertNotIn(p,('L0','L7'))
                else:self.assertEqual(p,original[i])
            self.assertEqual(env.training_metadata()['evaluation_elimination']['pending_reassignment_count'],0)
            env.reset(seed=999)
            self.assertEqual(env.cleared_profiles,{'L0','L7'})
            self.assertTrue(all(p not in ('L0','L7') for p in env.assigned))
            probabilities=env.training_metadata()['evaluation_elimination']['next_draw_probabilities']
            self.assertEqual(set(probabilities),set(env.profiles)-{'L0','L7'})
            self.assertTrue(all(abs(p-1/11)<1e-12 for p in probabilities.values()))
        finally:env.close()

    def test_all_cleared_has_empty_pool_and_old_fixed_mode_is_unchanged(self):
        for mode in ('eval_elimination','fixed_env_uniform'):
            cfg=self.config(duckll_sampling=mode)
            env=make_tensor_env(cfg.game,4,config=cfg,seed=6)
            try:
                env.reset(seed=6)
                result=env.on_evaluation(self.evaluation(self.profiles),global_step=4096)
                if mode=='fixed_env_uniform':
                    self.assertIsNone(result);self.assertFalse(env.training_complete)
                else:
                    self.assertTrue(env.training_complete);self.assertEqual(env.active_profiles,[])
                    self.assertEqual(env.training_metadata()['evaluation_elimination']['next_draw_probabilities'],{})
                    with self.assertRaisesRegex(RuntimeError,'cleared'):env.step(torch.zeros(4,dtype=torch.long))
                    with self.assertRaisesRegex(RuntimeError,'cleared'):env.reset(seed=6)
            finally:env.close()

    def test_real_trainer_logs_removal_and_saves_sampling_state(self):
        from training.extensions import train
        cfg=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,
            hidden_size=16,num_envs=4,num_steps=4,num_minibatches=2,update_epochs=2,
            learning_rate=1e-4,gamma=.99,gae_lambda=.95,seed=6,eval_interval=1)
        definition=game_definition('pikachu-volleyball')
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'train'
            with mock.patch.object(definition,'evaluate',side_effect=[self.evaluation(('L0',)),
                    self.evaluation(),self.evaluation()]),contextlib.redirect_stdout(io.StringIO()):
                result=train(cfg,self.config(),32,output)
            self.assertEqual(result['global_step'],32)
            self.assertEqual(result['stop_reason'],'budget_exhausted')
            state=result['environment_training']['evaluation_elimination']
            self.assertEqual(state['cleared_profiles'],['L0'])
            saved=torch.load(output/'final.pt',weights_only=False)
            self.assertEqual(saved['environment_training']['evaluation_elimination']['cleared_profiles'],['L0'])
            history=[json.loads(line) for line in (output/'sampling_history.jsonl').read_text().splitlines()]
            self.assertEqual(history[0]['newly_cleared'],['L0'])
            self.assertTrue(all('L0' not in h['active_profiles'] for h in history))

    def test_real_trainer_stops_after_all_profiles_cleared(self):
        from training.extensions import train
        cfg=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,
            hidden_size=16,num_envs=4,num_steps=4,num_minibatches=2,update_epochs=2,
            learning_rate=1e-4,gamma=.99,gae_lambda=.95,seed=6,eval_interval=1)
        definition=game_definition('pikachu-volleyball')
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'train'
            with mock.patch.object(definition,'evaluate',return_value=self.evaluation(self.profiles)),contextlib.redirect_stdout(io.StringIO()):
                result=train(cfg,self.config(),64,output)
            self.assertEqual(result['global_step'],16)
            self.assertEqual(result['stop_reason'],'all_duckll_profiles_cleared')
            self.assertTrue(result['environment_training']['evaluation_elimination']['all_cleared'])
            self.assertTrue((output/'final.pt').exists())


if __name__=='__main__':unittest.main()
