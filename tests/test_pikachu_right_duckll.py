"""Fixed per-world DuckLL draws, random drops and a single right-court learner."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from algorithms.registry import make_algorithm
from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from envs.registry import make_tensor_env
from models.registry import build_model


class RightDuckLLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def environment(self,**changes):
        values=dict(opponent='duckll13',learner_side='right',duckll_sampling='fixed_env_uniform',
                    random_ball_x=True,eval_learner_side='right',max_rally_frames=1)
        values.update(changes)
        return PikachuConfig(**values)

    def config(self):
        return PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,
            hidden_size=16,num_envs=4,num_steps=8,num_minibatches=2,update_epochs=2,
            learning_rate=1e-4,gamma=.99,gae_lambda=.95,seed=3,eval_interval=1)

    def test_fixed_profiles_survive_partial_autoresets_and_explicit_reseeding(self):
        cfg=self.environment()
        env=make_tensor_env(cfg.game,64,config=cfg,seed=3)
        duplicate=make_tensor_env(cfg.game,64,config=cfg,seed=3)
        try:
            first=env.reset(seed=3)
            original=list(env.assigned)
            self.assertGreater(len(set(original)),5)
            self.assertTrue(set(original).issubset(env.profiles))
            torch.testing.assert_close(first,duplicate.reset(seed=3),rtol=0,atol=0)
            self.assertEqual(original,duplicate.assigned)
            torch.testing.assert_close(first[:,-1],torch.ones(64))
            x=env.raw_observations[:,26].copy()
            self.assertTrue(np.all((x>=20)&(x<=432)))
            self.assertGreater(len(np.unique(x)),30)
            self.assertTrue(np.any(x<216) and np.any(x>216))
            np.testing.assert_array_equal(env.raw_observations[:,0],396)
            np.testing.assert_array_equal(env.raw_observations[:,13],36)
            for history in (28,30):np.testing.assert_array_equal(env.raw_observations[:,history],x)
            sent=[]
            call=env.runtime.call
            def recorded(**message):
                if message['op']=='reset':sent.append(message)
                return call(**message)
            with mock.patch.object(env.runtime,'call',side_effect=recorded):
                result=env.step(torch.zeros(64,dtype=torch.long))
                self.assertTrue(result.terminated.all())
                torch.testing.assert_close(result.rewards,-torch.ones(64))
                self.assertEqual(env.assigned,original)
                env.reset(seed=999)
                self.assertEqual(env.assigned,original)
                env._reset_rows(np.array([2,7,11]))
            for message in sent:
                self.assertEqual(message['profiles'],[original[i] for i in message['indices']])
                self.assertEqual(message['sides'],[1]*len(message['indices']))
                self.assertTrue(message['random_ball_x'])
            self.assertIsNone(env.training_metadata()['curriculum_frontier'])
            self.assertEqual(sum(env.training_metadata()['fixed_profile_counts'].values()),64)
        finally:
            env.close();duplicate.close()

    def test_single_model_uses35_features_and_rejects_left_court(self):
        model=build_model(self.config().to_dict())
        self.assertFalse(hasattr(model,'court_models'))
        self.assertEqual(model.linear[1].in_features,35)
        obs=torch.randn(8,36);obs[:,-1]=1
        logits=model(obs)
        action,lp,entropy,value=model.get_action_and_value(obs)
        lp2,entropy2,value2,representations=model.get_action_value_and_representations(obs,action)
        self.assertEqual(tuple(logits.shape),(8,18))
        for a,b in ((lp,lp2),(entropy,entropy2),(value,value2)):
            torch.testing.assert_close(a,b)
        obs[0,-1]=-1
        with self.assertRaisesRegex(ValueError,'Right-court policy'):
            model(obs)

    def test_right_only_evaluation_crosses_initial_serves_and_preserves_training_randomness(self):
        from envs.pikachu_volleyball.evaluate import evaluate
        cfg=self.environment(eval_episodes=4,eval_max_steps=5,eval_batch_profiles=True)
        model=build_model(self.config().to_dict())
        before=torch.get_rng_state().clone()
        result=evaluate(model,cfg,seed=19)
        torch.testing.assert_close(before,torch.get_rng_state(),rtol=0,atol=0)
        self.assertEqual(result['matches'],52)
        self.assertEqual(result['by_side']['left']['matches'],0)
        self.assertEqual(result['by_side']['right']['matches'],52)
        self.assertEqual(result['by_side_serve']['right_left']['matches'],26)
        self.assertEqual(result['by_side_serve']['right_right']['matches'],26)
        self.assertTrue(all(row['side']=='right' for row in result['episodes']))

    def test_actual_train_checkpoint_and_both_original_start_evaluation_modes(self):
        from training.extensions import train
        from envs.pikachu_volleyball.evaluate import evaluate_builtin
        cfg=self.config();envcfg=self.environment(eval_max_steps=5,eval_batch_profiles=True)
        torch.manual_seed(3)
        initial=build_model(cfg.to_dict()).state_dict()
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'right'
            with contextlib.redirect_stdout(io.StringIO()):
                result=train(cfg,envcfg,64,output)
            checkpoint=torch.load(output/'final.pt',weights_only=False)
            self.assertEqual(result['global_step'],64)
            self.assertEqual(set(checkpoint['optimizer_state_dict']),{'state','param_groups'})
            self.assertTrue(checkpoint['optimizer_state_dict']['state'])
            self.assertTrue(any(not torch.equal(v,initial[k]) for k,v in checkpoint['model_state_dict'].items()))
            self.assertEqual(result['final_eval']['by_side']['right']['matches'],26)
            self.assertEqual(result['environment_training']['learner_side'],'right')
            model=build_model(checkpoint['config'])
            model.load_state_dict(checkpoint['model_state_dict'],strict=True)
            builtin=evaluate_builtin(model,envcfg)
            self.assertEqual(builtin['by_side']['left']['rallies'],0)
            self.assertEqual(builtin['by_side']['right']['rallies'],4)


if __name__=='__main__':
    unittest.main()
