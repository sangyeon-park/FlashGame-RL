"""Registration and pinned native LYiHub environment contracts."""
import unittest
from pathlib import Path
import torch
from envs.qwop_lyihub.config import LYiHubConfig

class ConfigurationTests(unittest.TestCase):
    def test_registration_modes_and_checkpoint_schema(self):
        from envs.registry import game_definition,resolve_config,make
        from training.checkpoints import checkpoint_env_config
        from algorithms.registry import validate_combination
        for mode,dim in [('classic_100m',68),('hurdle_110m',66),('long_jump_30m',68)]:
            cfg=resolve_config('qwop-lyihub',task=mode)
            self.assertEqual(game_definition('qwop-lyihub').dimensions(cfg),(dim,16))
            self.assertEqual(checkpoint_env_config({'env_config':cfg.to_dict()}),cfg)
        validate_combination('ppo','qwop-lyihub')
        with self.assertRaises(ValueError):resolve_config('qwop-lyihub',reward_profile='hurdle_110m')
        with self.assertRaises(ValueError):LYiHubConfig(action_repeat=2).validate()
        with self.assertRaises(ValueError):LYiHubConfig(policy_encoding='unknown').validate()

    def test_fixed_physical_units_and_legacy_default(self):
        import numpy as np
        from envs.qwop_lyihub.state import encode,decode
        from training.checkpoints import checkpoint_env_config
        old=LYiHubConfig().to_dict();old.pop('policy_encoding')
        self.assertEqual(checkpoint_env_config({'env_config':old}).policy_encoding,'raw_v0')
        cfg=LYiHubConfig(policy_encoding='physical_units_v1');x=np.zeros(68,dtype=np.float32)
        x[:5]=[10,429.8/40,3.141592653589793,25,-25]
        x[60:]=[100,120,500,1000,0,1,0,1]
        y=encode(x,cfg)
        np.testing.assert_allclose(y[:5],[1,0,1,1,-1],atol=2e-7)
        np.testing.assert_allclose(y[60:],[1,1,.5,1,0,1,0,1],atol=2e-7)
        np.testing.assert_allclose(decode(y,cfg),x,atol=2e-5)
        np.testing.assert_array_equal(encode(x,LYiHubConfig()),x)

@unittest.skipUnless(Path('games/qwop_lyihub/vendor/bin/_running_env.cp310-win_amd64.pyd').exists(),'Build the pinned native module first')
class NativeTests(unittest.TestCase):
    def test_final_observation_autoreset_and_inactive_isolation(self):
        from envs.registry import make_tensor_env
        torch.set_num_threads(1);env=make_tensor_env('qwop-lyihub',2)
        try:
            initial=env.reset()
            for frame in range(1,200):
                r=env.step(torch.tensor([4,1]),active_mask=[True,False])
                self.assertTrue(torch.equal(r.obs[1],initial[1]));self.assertEqual(float(r.rewards[1]),0)
                if r.terminated[0] or r.truncated[0]:break
            self.assertEqual(frame,58)
            self.assertTrue(torch.equal(r.obs[0],initial[0]));self.assertFalse(torch.equal(r.final_obs[0],initial[0]))
            self.assertEqual(int(r.episode_frames[0]),58);self.assertFalse(bool(r.episode_success[0]))
        finally:env.close()
    def test_saving_reload_and_evaluation(self):
        import tempfile,contextlib,io
        from configs.schema import PPOConfig
        from training.extensions import train
        from training.checkpoints import checkpoint_env_config
        from envs.registry import game_definition
        from models.registry import build_model
        cfg=PPOConfig(model='lyihub_tanh',num_envs=4,num_steps=8,num_minibatches=2,update_epochs=1,hidden_size=32,learning_rate=1e-4,
                      observation_dim=68,action_dim=16,eval_interval=100,seed=2)
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            out=Path(folder)/'run';r=train(cfg,LYiHubConfig(),32,out)
            self.assertEqual(r['global_step'],32)
            saved=torch.load(out/'final.pt',map_location='cpu',weights_only=False)
            model=build_model(saved['config']);model.load_state_dict(saved['model_state_dict'])
            env=checkpoint_env_config(saved);self.assertEqual(env.game,'qwop-lyihub')
            replay=game_definition(env.game).evaluate(model,env)
            self.assertEqual(replay['frames'],r['final_eval']['frames']);self.assertEqual(replay['ep_return'],r['final_eval']['ep_return'])

    def test_normalized_relu_checkpoint_and_final_observation(self):
        import tempfile,contextlib,io
        from configs.schema import PPOConfig
        from training.extensions import train
        from training.checkpoints import checkpoint_env_config
        from envs.registry import game_definition,make_tensor_env
        from models.registry import build_model
        from envs.qwop_lyihub.state import encode
        import numpy as np
        cfg=LYiHubConfig(policy_encoding='physical_units_v1')
        raw=make_tensor_env('qwop-lyihub',1);normal=make_tensor_env('qwop-lyihub',1,config=cfg)
        try:
            a=raw.reset();b=normal.reset();np.testing.assert_array_equal(b.numpy(),encode(a.numpy(),cfg))
            for _ in range(58):
                a=raw.step([4]);b=normal.step([4])
                np.testing.assert_array_equal(b.obs.numpy(),encode(a.obs.numpy(),cfg))
                np.testing.assert_array_equal(b.final_obs.numpy(),encode(a.final_obs.numpy(),cfg))
                self.assertTrue(torch.equal(a.rewards,b.rewards));self.assertTrue(torch.equal(a.terminated,b.terminated))
            self.assertTrue(b.terminated[0]);self.assertFalse(torch.equal(b.obs,b.final_obs))
        finally:raw.close();normal.close()
        learner=PPOConfig(model='mlp',num_envs=4,num_steps=8,num_minibatches=2,update_epochs=1,hidden_size=32,
            observation_dim=68,action_dim=16,seed=2)
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            out=Path(folder)/'run';result=train(learner,cfg,32,out)
            saved=torch.load(out/'final.pt',map_location='cpu',weights_only=False)
            restored=checkpoint_env_config(saved);self.assertEqual(restored.policy_encoding,'physical_units_v1')
            model=build_model(saved['config']);model.load_state_dict(saved['model_state_dict'])
            replay=game_definition(restored.game).evaluate(model,restored)
            self.assertEqual(replay['ep_return'],result['final_eval']['ep_return']);self.assertEqual(replay['frames'],result['final_eval']['frames'])

if __name__=='__main__':unittest.main()
