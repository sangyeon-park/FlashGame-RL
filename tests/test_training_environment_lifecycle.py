"""Baseline must finish before any persistent training world is allocated."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from dataclasses import replace
import torch
from configs.schema import EnvConfig, PQNConfig, PPOConfig
from envs.registry import make_tensor_env, resolve_config
from training.trainers import on_policy


class TrainingEnvironmentLifecycleTests(unittest.TestCase):
    def test_baseline_precedes_training_and_resume_reuses_baseline(self):
        torch.set_num_threads(1)
        for config in (PQNConfig(), PPOConfig()):
            with self.subTest(algorithm=config.algorithm), tempfile.TemporaryDirectory() as temp:
                config=replace(config,num_envs=2,num_steps=2,num_minibatches=1,
                               update_epochs=1,hidden_size=8,seed=1,eval_interval=1)
                env_config=resolve_config('walk-the-stork',max_episode_steps=4,eval_max_steps=4)
                output=Path(temp)/'run';events=[];active=[0]
                real_baseline=on_policy.evaluate_random_baseline
                def baseline(*args,**kwargs):
                    self.assertEqual(active[0],0)
                    events.append('baseline')
                    return real_baseline(*args,**kwargs)
                def create(*args,**kwargs):
                    events.append('training_create');active[0]+=1
                    env=make_tensor_env(*args,**kwargs);close=env.close;closed=[False]
                    def finish():
                        if not closed[0]:
                            events.append('training_close');active[0]-=1;closed[0]=True
                        close()
                    env.close=finish
                    return env
                with mock.patch.object(on_policy,'evaluate_random_baseline',side_effect=baseline) as probe, \
                     mock.patch('envs.registry.make_tensor_env',side_effect=create), \
                     contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    result=on_policy.train(config,env_config,4,output,'training','cpu',baseline_episodes=2)
                    self.assertEqual(result['state'],'completed')
                    self.assertEqual(events,['baseline','training_create','training_close'])
                    metadata=json.loads((output/'config.json').read_text(encoding='utf8'))
                    result=on_policy.train(config,env_config,8,output,'training','cpu',
                                          resume=output/'final.pt',baseline_episodes=2)
                    self.assertEqual(result['state'],'completed');probe.assert_called_once()
                    self.assertEqual(active[0],0)
                    resumed=json.loads((output/'config.json').read_text(encoding='utf8'))
                    self.assertEqual(metadata['random_baseline'],resumed['random_baseline'])
                    self.assertEqual(metadata['initial_model_sha256'],resumed['initial_model_sha256'])

    def test_baseline_failure_never_allocates_training_worlds(self):
        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.object(on_policy,'evaluate_random_baseline',side_effect=RuntimeError('baseline failed')), \
             mock.patch('envs.registry.make_tensor_env') as create:
            config=replace(PQNConfig(),num_envs=2,num_steps=2,num_minibatches=1,hidden_size=8)
            with self.assertRaisesRegex(RuntimeError,'baseline failed'):
                on_policy.train(config,resolve_config('walk-the-stork'),4,Path(temp)/'run','training','cpu')
            create.assert_not_called()


if __name__=='__main__':unittest.main()
