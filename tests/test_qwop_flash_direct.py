"""Direct-worker isolation and checkpoint migration contracts."""
import contextlib
from dataclasses import replace
import io
import json
import struct
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from envs.qwop.flash.config import FlashConfig


@unittest.skipUnless(Path('games/qwop/flash/assets/plain_physics.cjs').exists(),'Requires extracted Flash assets')
class DirectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_world_isolation_reset_and_inactive(self):
        from games.qwop.flash.fast_runtime import DirectRunner
        one=DirectRunner(1,limit=60);many=DirectRunner(3,limit=60)
        try:
            initial=one.initial.copy()
            for frame in range(100):
                action=[4,5,10][frame%3]
                a=one.step([action]);b=many.step([0,15,action])
                for x,y in zip(a,b):np.testing.assert_array_equal(x[0],y[2])
            np.testing.assert_array_equal(initial,one.reset())
            a=one.step([4],[0])
            np.testing.assert_array_equal(a[0],initial)
            self.assertEqual(a[2][0,0],0.)
            self.assertEqual(a[2][0,2],0.)
        finally:one.close();many.close()

    def test_tensor_final_state_and_timeout(self):
        from envs.registry import make_tensor_env
        env=make_tensor_env('qwop',2,version='flash',config=FlashConfig(backend='direct',workers=2,max_episode_steps=3))
        try:
            initial=env.reset()
            for _ in range(3):outcome=env.step([4,0],active_mask=[True,False])
            self.assertEqual(outcome.terminated.tolist(),[True,False])
            self.assertEqual(outcome.episode_frames.tolist(),[3,0])
            self.assertTrue(torch.equal(initial,outcome.obs))
            self.assertFalse(torch.equal(initial[0],outcome.final_obs[0]))
        finally:env.close()

    def test_native_landing_and_fallen_after_jump_termination_distinction(self):
        from games.qwop.flash.fast_runtime import DirectRunner
        for dx,clean in [(1000.,True),(990.,False)]:
            r=DirectRunner(1,limit=32,autoreset=False)
            try:
                r.request(struct.pack('<I4d',4,dx,-2.,0.,0.));r.request(struct.pack('<I',5))
                for _ in range(16):obs,_,stats=r.step([0])
                if clean:
                    self.assertEqual(stats[0,1],1);self.assertEqual(stats[0,6],1)
                else:
                    self.assertEqual(obs[0,280],1);self.assertEqual(obs[0,281],0)
                    r.request(struct.pack('<II2d',6,1,1001.,8.9))
                    obs,_,stats=r.step([0])
                    self.assertEqual(obs[0,281],1);self.assertEqual(obs[0,282],1)
                    self.assertEqual(obs[0,283],0);self.assertEqual(stats[0,1],0)
                    for _ in range(15):obs,_,stats=r.step([0])
                    self.assertEqual(stats[0,1],1);self.assertEqual(stats[0,6],0)
            finally:r.close()

    def test_legacy_checkpoint_continues_model_optimizer_and_budget(self):
        from configs.schema import PPOConfig
        from training.extensions import train
        config=PPOConfig(num_envs=4,num_steps=8,num_minibatches=2,update_epochs=2,
            hidden_size=32,learning_rate=1e-4,seed=2,eval_interval=1,plasticity_interval=10,
            observation_dim=253,action_dim=16)
        env=FlashConfig(backend='direct',workers=1,max_episode_steps=8,eval_max_steps=8)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            folder=Path(folder);a=folder/'a';b=folder/'b'
            train(config,env,32,a)
            old=torch.load(a/'final.pt',weights_only=False)
            old.pop('training_state',None)
            old['env_config'].pop('backend',None)
            torch.save(old,a/'legacy.pt')
            result=train(config,env,64,b,resume_from=a/'legacy.pt')
            start=torch.load(b/'resume_start.pt',weights_only=False)
            final=torch.load(b/'final.pt',weights_only=False)
            self.assertEqual(result['global_step'],64)
            self.assertEqual(start['global_step'],32)
            self.assertEqual(final['iteration'],2)
            for name,value in old['model_state_dict'].items():torch.testing.assert_close(start['model_state_dict'][name],value,rtol=0,atol=0)
            for key,state in old['optimizer_state_dict']['state'].items():
                for name,value in state.items():
                    torch.testing.assert_close(start['optimizer_state_dict']['state'][key][name],value,rtol=0,atol=0)
            self.assertTrue(any(not torch.equal(v,final['model_state_dict'][k]) for k,v in start['model_state_dict'].items()))
            audit=json.loads((b/'resume_audit.json').read_text())
            self.assertTrue(audit['optimizer_restored']);self.assertFalse(audit['rng_restored'])
            with self.assertRaises(ValueError):train(replace(config,learning_rate=2e-4),env,64,folder/'bad',resume_from=a/'legacy.pt')


if __name__=='__main__':unittest.main()
