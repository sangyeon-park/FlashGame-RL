"""Policy projection preserves native transitions, boundaries and saved input ABIs."""
from dataclasses import replace
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import torch
import flashgame_rl
from envs.registry import resolve_config, game_definition
from envs.qwop.html import state
from training.checkpoints import checkpoint_env_config
from models.registry import build_model
from configs.schema import PQNConfig, PPOConfig
from configs.off_policy import SACConfig, FastConfig


class QWOPObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_exact_selection_layout(self):
        self.assertEqual(len(state.NATIVE_FEATURES),288)
        self.assertEqual(len(state.EXCLUDED_FEATURES),35)
        self.assertEqual(state.observation_dim(),253)
        self.assertTrue(state.EXCLUDED_FEATURES.isdisjoint(state.FEATURES))
        native=torch.arange(2*288,dtype=torch.float32).reshape(2,288)
        indices=[state.NATIVE_FEATURES.index(name) for name in state.FEATURES]
        torch.testing.assert_close(state.encode(native),native[:,indices],rtol=0,atol=0)

    def test_native_and_reduced_actions_rewards_final_obs_and_active_mask_match(self):
        config=resolve_config('qwop',task='completion_time',qwop_completion_horizon=5,
            max_episode_steps=5,eval_max_steps=5,qwop_workers=1,qwop_worker_mode='thread')
        original=flashgame_rl.make_tensor_env('qwop',2,config=replace(config,qwop_observation_features=state.NATIVE_FEATURES))
        reduced=flashgame_rl.make_tensor_env('qwop',2,config=config)
        try:
            torch.testing.assert_close(reduced.reset(),state.encode(original.reset()),rtol=0,atol=0)
            saw_timeout=False
            for t in range(36):
                actions=torch.tensor([t%16,(t*7+3)%16])
                active=torch.tensor([True,t%3!=0])
                a=original.step(actions,active_mask=active);b=reduced.step(actions,active_mask=active)
                torch.testing.assert_close(b.obs,state.encode(a.obs),rtol=0,atol=0)
                if a.final_obs is None:
                    self.assertIsNone(b.final_obs)
                else:
                    torch.testing.assert_close(b.final_obs,state.encode(a.final_obs),rtol=0,atol=0)
                for name in ('rewards','terminated','truncated','episode_frames','episode_distance','episode_returns','transition_frames'):
                    torch.testing.assert_close(getattr(a,name),getattr(b,name),rtol=0,atol=0)
                saw_timeout |= bool(b.terminated.any())
            self.assertTrue(saw_timeout)
        finally:original.close();reduced.close()

    def test_all_five_models_accept_reduced_inputs_and_restore_checkpoints(self):
        configs=[PQNConfig(observation_dim=253,action_dim=16,hidden_size=8),
            PPOConfig(observation_dim=253,action_dim=16,hidden_size=8),
            SACConfig(hidden_size=8),FastConfig(actor_hidden=16,critic_hidden=16),
            FastConfig.td3(actor_hidden=16,critic_hidden=16)]
        for config in configs:
            with self.subTest(algorithm=config.algorithm):
                self.assertEqual(config.observation_dim,253)
                model=build_model(config.to_dict()).eval()
                restored=build_model(config.to_dict()).eval();restored.load_state_dict(model.state_dict())
                obs=torch.randn(2,253)
                torch.testing.assert_close(restored(obs),model(obs),rtol=0,atol=0)
                self.assertEqual(model(obs).shape,(2,16))

    def test_saved_schema_overrides_future_default_and_legacy_abi_is_restored(self):
        config=resolve_config('qwop',qwop_workers=1,qwop_worker_mode='thread')
        saved={'config':{'observation_dim':253},'env_config':config.to_dict()}
        restored=checkpoint_env_config(saved)
        self.assertEqual(tuple(restored.qwop_observation_features),state.FEATURES)
        with mock.patch.object(state,'FEATURES',('torso.x/1000',)):
            self.assertEqual(game_definition('qwop').dimensions(restored),(253,16))
        old=dict(saved['env_config']);old.pop('qwop_observation_features')
        legacy=checkpoint_env_config({'config':{'observation_dim':288},'env_config':old})
        self.assertEqual(tuple(legacy.qwop_observation_features),state.NATIVE_FEATURES)
        self.assertEqual(game_definition('qwop').dimensions(legacy),(288,16))
        selected=replace(config,qwop_observation_features=('torso.x/1000','frame/(limit or 7500)'))
        self.assertEqual(game_definition('qwop').dimensions(selected),(2,16))
        self.assertEqual(selected.to_dict()['qwop_observation_features'],list(selected.qwop_observation_features))

    def test_legacy_native_checkpoint_evaluation_and_pqn_ppo_resume(self):
        from training.trainers.on_policy import train
        from training.evaluators.qwop import evaluate_qwop
        config=resolve_config('qwop',task='completion_time',qwop_completion_horizon=3,
            max_episode_steps=3,eval_max_steps=3,qwop_workers=1,qwop_worker_mode='thread',
            qwop_observation_features=state.NATIVE_FEATURES)
        for cls in (PQNConfig,PPOConfig):
            learner=cls(gamma=1.,hidden_size=8,num_envs=2,num_steps=4,num_minibatches=2,
                update_epochs=1,seed=27)
            with self.subTest(algorithm=learner.algorithm),tempfile.TemporaryDirectory() as temporary,contextlib.redirect_stdout(io.StringIO()):
                output=Path(temporary)/'legacy'
                train(learner,config,8,output,'training','cpu',baseline_episodes=1)
                saved=torch.load(output/'final.pt',weights_only=False)
                saved['env_config'].pop('qwop_observation_features')
                torch.save(saved,output/'final.pt')
                restored=checkpoint_env_config(saved)
                model=build_model(saved['config']);model.load_state_dict(saved['model_state_dict'])
                result=evaluate_qwop(model,restored)
                self.assertEqual(result['episodes'],saved['eval']['episodes'])
                train(learner,replace(config,qwop_observation_features=None),16,output,'training','cpu',
                    resume=output/'final.pt',baseline_episodes=1)
                resumed=torch.load(output/'final.pt',weights_only=False)
                self.assertEqual(resumed['config']['observation_dim'],288)
                self.assertEqual(resumed['global_step'],16)
                self.assertEqual(resumed['env_config']['qwop_observation_features'],list(state.NATIVE_FEATURES))
