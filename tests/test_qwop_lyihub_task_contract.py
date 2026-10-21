"""Finite task bootstrap semantics and exact reward capability requirements."""
import unittest
from pathlib import Path
import torch

class TaskContractTests(unittest.TestCase):
    def test_versioned_timeout_and_unversioned_checkpoint(self):
        from envs.registry import resolve_config
        from envs.qwop_lyihub.config import LYiHubConfig
        from training.checkpoints import checkpoint_env_config
        self.assertFalse(resolve_config('qwop-lyihub').timeout_bootstrap)
        self.assertFalse(checkpoint_env_config({'env_config':LYiHubConfig().to_dict()}).timeout_bootstrap)
        old=LYiHubConfig().to_dict();old.pop('timeout_bootstrap')
        self.assertTrue(checkpoint_env_config({'env_config':old}).timeout_bootstrap)
        with self.assertRaises(ValueError):LYiHubConfig(timeout_bootstrap=1).validate()

    def test_exact_reward_rejects_missing_actual_telemetry(self):
        from envs.qwop_lyihub.reward import require_telemetry,REQUIRED_TELEMETRY
        require_telemetry(REQUIRED_TELEMETRY)
        with self.assertRaisesRegex(RuntimeError,'body_masses.*floor_top.*motor_torque_caps.*motor_torques'):
            require_telemetry(['body_velocity_x','head_y','torso_angle'])
        from envs.registry import resolve_config
        with self.assertRaisesRegex(RuntimeError,'unavailable DLL telemetry'):
            resolve_config('qwop-lyihub',task='humanoid+speed')

    def test_evaluation_top_level_flags_enable_fast_checkpoint(self):
        from envs.qwop_lyihub.evaluate import evaluate
        from envs.qwop_lyihub.config import LYiHubConfig
        from training.fast_checkpoint import fast_finish_time
        from models.registry import build_model
        path=Path('runs/qwop-lyihub/ppo_classic100m_seed2_relu_normalized_scratch_20261020_203924/best.pt')
        if not path.exists():self.skipTest('Recorded completed policy is not present')
        from training.checkpoints import checkpoint_env_config
        c=torch.load(path,map_location='cpu',weights_only=False);model=build_model(c['config']);model.load_state_dict(c['model_state_dict'])
        result=evaluate(model,checkpoint_env_config(c))
        self.assertTrue(result['terminated']);self.assertFalse(result['truncated'])
        self.assertAlmostEqual(fast_finish_time(result),73.16666412353516,places=5)

    def test_actual_native_timeout_bootstrap_target(self):
        from dataclasses import replace
        from unittest.mock import patch
        from envs.qwop_lyihub.config import LYiHubConfig
        from envs.qwop_lyihub.env import LYiHubBatch
        from configs.schema import PPOConfig
        from algorithms.ppo import PPOAgent
        if not Path('games/qwop_lyihub/vendor/bin/_running_env.cp310-win_amd64.pyd').exists():
            self.skipTest('Original DLL extension is unavailable')
        torch.set_num_threads(1);env=LYiHubBatch(LYiHubConfig(),2,'cpu',autoreset=False)
        try:
            env.reset()
            for _ in range(3600):result=env.step([2,2])
            self.assertTrue(result.truncated.all());self.assertFalse(result.terminated.any())
            self.assertTrue(env.bootstrap_termination(result).all())
            cfg=PPOConfig(num_envs=2,num_steps=1,num_minibatches=1,update_epochs=1,
                hidden_size=16,observation_dim=68,action_dim=16,norm_adv=False)
            agent=PPOAgent(cfg,'cpu');agent.values_buf.fill_(7.)
            with patch.object(agent.model,'get_value',return_value=torch.full((2,1),7.)):
                agent.record_outcomes(0,result.rewards,env.bootstrap_termination(result),result.truncated,result.final_obs)
                returns=agent.compute_returns(result.obs)[1]
                torch.testing.assert_close(returns[0],result.rewards)
                env.config=replace(env.config,timeout_bootstrap=True)
                self.assertFalse(env.bootstrap_termination(result).any())
                agent.record_outcomes(0,result.rewards,env.bootstrap_termination(result),result.truncated,result.final_obs)
                legacy=agent.compute_returns(result.obs)[1]
                torch.testing.assert_close(legacy[0],result.rewards+.99*7.)
            self.assertTrue(result.truncated.all());self.assertFalse(result.terminated.any())
        finally:env.close()

if __name__=='__main__':unittest.main()
