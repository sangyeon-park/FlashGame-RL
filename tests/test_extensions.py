"""Prove extension construction/CLI works beyond the original three games."""
import contextlib
from dataclasses import replace
import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import flashgame_rl
from algorithms.interfaces import AlgorithmDefinition, RolloutAlgorithm, ReplayAlgorithm
from models.interfaces import ModelDefinition, QNetwork
from envs.interfaces import GameDefinition, BatchEnvironment


class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.example = importlib.import_module('examples.extending')

    @classmethod
    def tearDownClass(cls):
        # Registration is process-global, so restore it for unrelated test suites.
        from envs.registry import GAMES, GAME_DEFINITIONS
        from models.registry import MODELS
        from algorithms.registry import ALGORITHMS, ALGORITHM_DEFINITIONS
        GAMES.pop('extension-counter'); GAME_DEFINITIONS.pop('extension-counter')
        MODELS.pop('residual_q'); ALGORITHMS.pop('example_q'); ALGORITHM_DEFINITIONS.pop('example_q')
        gym.envs.registry.pop('FlashGameRL/ExtensionCounter-v0')
        sys.modules.pop('examples.extending',None)

    def test_abstract_contracts_cannot_be_instantiated_incomplete(self):
        for cls in (GameDefinition, BatchEnvironment, ModelDefinition, QNetwork, AlgorithmDefinition, RolloutAlgorithm, ReplayAlgorithm):
            with self.subTest(cls=cls.__name__), self.assertRaises(TypeError): cls()

    def test_duplicate_registration_never_overwrites(self):
        with self.assertRaises(ValueError): flashgame_rl.register_game(self.example.CounterGame())
        with self.assertRaises(ValueError): flashgame_rl.register_model(self.example.ResidualDefinition())
        with self.assertRaises(ValueError): flashgame_rl.register_algorithm(self.example.ExampleAlgorithm())
        with self.assertRaises(TypeError): flashgame_rl.register_game(object())

    def test_new_game_uses_scalar_vector_tensor_and_gym_registration(self):
        scalar = gym.make('FlashGameRL/ExtensionCounter-v0').unwrapped
        vector = gym.make_vec('FlashGameRL/ExtensionCounter-v0',num_envs=2)
        tensor = flashgame_rl.make_tensor_env('extension-counter',2)
        try:
            check_env(scalar,skip_render_check=True)
            scalar.reset(seed=7); vector.reset(seed=7); tensor.reset(seed=7)
            for _ in range(3):
                obs,r,t,x,info=scalar.step(2)
                batch,_,term,_,infos=vector.step(np.array([2,1]))
                outcome=tensor.step(torch.tensor([2,1]))
            self.assertTrue(t); self.assertFalse(x)
            self.assertEqual(term.tolist(),[True,False])
            np.testing.assert_array_equal(obs,infos['final_obs'][0])
            np.testing.assert_array_equal(batch,outcome.obs.numpy())
            saved=infos['final_obs'].copy()
            vector.step(np.array([1,1]))
            np.testing.assert_array_equal(saved,infos['final_obs'])
            with self.assertRaises(gym.error.ResetNeeded): scalar.step(2)
        finally: scalar.close(); vector.close(); tensor.close(); scalar.close(); tensor.close()

    def test_custom_model_injection_and_plasticity_without_linear_attribute(self):
        from configs.schema import PQNConfig
        from algorithms.registry import make_algorithm
        from training.metrics import measure_plasticity
        config=PQNConfig(model='residual_q',observation_dim=2,action_dim=3,hidden_size=8,
                         num_envs=2,num_steps=4,num_minibatches=2,sigreg_lambda=.01)
        agent=make_algorithm(config,game='extension-counter')
        self.assertIsInstance(agent,RolloutAlgorithm)
        self.assertIsInstance(agent.model,self.example.ResidualQ)
        obs=torch.randn(8,2)
        weights={k:v.clone() for k,v in agent.model.state_dict().items()}
        state=torch.random.get_rng_state().clone()
        agent.model.train(); agent.model.hidden.eval()
        modes=[m.training for m in agent.model.modules()]
        metrics=measure_plasticity(agent.model,obs,np.random.default_rng(10))
        self.assertEqual(metrics['plasticity_sample_size'],8)
        self.assertEqual(modes,[m.training for m in agent.model.modules()])
        torch.testing.assert_close(torch.random.get_rng_state(),state,rtol=0,atol=0)
        for k,v in weights.items():torch.testing.assert_close(v,agent.model.state_dict()[k],rtol=0,atol=0)
        self.assertTrue(all(not m._forward_hooks for m in agent.model.modules()))
        with self.assertRaises(ValueError): make_algorithm(replace(config,algorithm='pqn'),model_name='flash_mlp')

    def command(self,*args):
        result=subprocess.run([sys.executable,*args],cwd=Path(__file__).resolve().parents[1],
                              capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=90)
        self.assertEqual(result.returncode,0,result.stderr[-3500:])
        return result.stdout

    def test_pqn_ppo_new_game_training_and_checkpoint_model_roundtrip(self):
        from models.registry import build_model
        with tempfile.TemporaryDirectory() as temporary:
            for algorithm,model in [('pqn','residual_q'),('ppo','mlp')]:
                output=Path(temporary)/algorithm
                self.command('-m','training.train','--plugin','examples.extending','--game','extension-counter',
                    '--algorithm',algorithm,'--model',model,'--total-timesteps','16','--num-envs','2','--num-steps','4',
                    '--num-minibatches','2','--hidden-size','8','--output',str(output))
                checkpoint=torch.load(output/'final.pt',weights_only=False)
                restored=build_model(checkpoint['config']);restored.load_state_dict(checkpoint['model_state_dict'],strict=True)
                self.assertEqual(restored(torch.zeros(1,2)).shape,(1,3))
                report=output/'evaluation.json'
                self.command('-m','training.evaluate',str(output/'final.pt'),'--plugin','examples.extending','--output',str(report))
                self.assertEqual(json.loads(report.read_text())['checkpoint_global_step'],16)

    def test_new_algorithm_can_train_evaluate_and_list_through_public_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'tutorial'
            self.command('-m','flashgame_rl','train','--plugin','examples.extending','--game','extension-counter',
                         '--algorithm','example_q','--total-timesteps','8','--output',str(output))
            report=output/'evaluation.json'
            self.command('-m','flashgame_rl','evaluate',str(output/'final.pt'),'--plugin','examples.extending','--output',str(report))
            self.assertEqual(json.loads(report.read_text())['checkpoint_global_step'],8)
            listing=json.loads(self.command('-m','flashgame_rl','list','--plugin','examples.extending'))
            self.assertIn('extension-counter',listing['algorithms']['pqn'])
            self.assertIn('example_q',listing['algorithms'])
            self.assertIn('residual_q',listing['models'])

    def test_documented_schema_dimensions_and_reward_samples(self):
        from tools.benchmark.export_mdp_examples import observation_schema
        for game,dim in [('walk-the-stork',3),('struggling',167),('qwop',288)]:
            self.assertEqual(len(observation_schema(game)),dim)
        schema=observation_schema('qwop')
        self.assertEqual(schema[147],'leftHip.motor_speed/10')
        self.assertEqual(schema[202],'rightHip.motor_speed/10')
        root=Path(__file__).resolve().parents[1]/'docs/mdp/examples'
        for game in ('walk-the-stork','struggling','qwop'):
            data=json.loads((root/(game+'.json')).read_text(encoding='utf-8'))
            self.assertEqual(data['observation_schema'],observation_schema(game))
            self.assertEqual(len(data['transitions']),7)
            self.assertEqual(len(data['transitions'][0]['obs']),len(data['observation_schema']))
