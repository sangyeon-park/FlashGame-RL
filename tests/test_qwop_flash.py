"""Flash integration checks: native reset/termination, task caps and PPO saving."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from envs.qwop.flash.config import FlashConfig


class FlashConfigTests(unittest.TestCase):
    def test_record_input_schema_and_algorithm_support(self):
        from envs.registry import resolve_config,game_definition
        from algorithms.registry import validate_combination
        config=resolve_config('qwop', version='flash')
        self.assertEqual(game_definition('qwop', version='flash').dimensions(config),(253,16))
        validate_combination('ppo','qwop/flash')
        with self.assertRaises(ValueError):FlashConfig(target_speed=4).validate()


@unittest.skipUnless(os.name=='nt' and Path('games/qwop/flash/assets/training.swf').exists(),
                     'Requires locally downloaded Flash assets and Windows Ruffle')
class FlashIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_fall_preserves_final_observation_and_autoresets(self):
        from envs.registry import make_tensor_env
        env=make_tensor_env('qwop',2,version='flash',config=FlashConfig(workers=1))
        try:
            initial=env.reset()
            for frame in range(1,80):
                result=env.step(torch.tensor([4,4]))
                if result.terminated.any():break
            self.assertEqual(frame,56)
            self.assertTrue(result.terminated.all())
            self.assertFalse(result.episode_success.any())
            self.assertFalse(result.truncated.any())
            self.assertTrue(torch.equal(result.obs,initial))
            self.assertFalse(torch.equal(result.final_obs,initial))
            self.assertTrue(torch.isfinite(result.episode_returns).all())
        finally:env.close();env.close()

    def test_task_timeout_and_inactive_row(self):
        from envs.registry import make_tensor_env
        env=make_tensor_env('qwop',2,version='flash',config=FlashConfig(workers=1,max_episode_steps=3),autoreset=False)
        try:
            initial=env.reset()
            for _ in range(3):result=env.step(torch.tensor([0,4]),active_mask=[True,False])
            self.assertEqual(result.episode_frames.tolist(),[3,0])
            self.assertEqual(result.terminated.tolist(),[True,False])
            self.assertEqual(result.transition_frames.tolist(),[1,0])
            self.assertEqual(float(result.rewards[1]),0.)
            self.assertTrue(torch.equal(result.obs[1],initial[1]))
            with self.assertRaises(ValueError):env.step(torch.tensor([16,0]))
        finally:env.close()

    def test_ppo_update_checkpoint_reload(self):
        from configs.schema import PPOConfig
        from training.extensions import train
        from training.checkpoints import checkpoint_env_config
        from models.registry import build_model
        config=PPOConfig(num_envs=4,num_steps=8,num_minibatches=2,update_epochs=2,
            hidden_size=32,layer_norm=False,learning_rate=1e-4,seed=2,
            eval_interval=1,plasticity_interval=10,observation_dim=253,action_dim=16)
        env_config=FlashConfig(workers=1,max_episode_steps=64,eval_max_steps=64)
        with tempfile.TemporaryDirectory(prefix='qwop-flash-smoke-') as temp:
            output=Path(temp)/'run'
            with contextlib.redirect_stdout(io.StringIO()):
                result=train(config,env_config,32,output)
            self.assertEqual(result['global_step'],32)
            self.assertEqual(result['state'],'completed')
            for name in ('best','latest','final'):
                checkpoint=torch.load(output/(name+'.pt'),weights_only=False)
                model=build_model(checkpoint['config'])
                model.load_state_dict(checkpoint['model_state_dict'],strict=True)
                self.assertEqual(checkpoint_env_config(checkpoint).game,'qwop/flash')
                self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
            self.assertIn('initial_model_sha256',json.loads((output/'config.json').read_text()))


if __name__=='__main__':unittest.main()
