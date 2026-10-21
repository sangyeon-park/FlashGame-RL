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
from envs.qwop_flash.config import FlashConfig


@unittest.skipUnless(Path('games/qwop_flash/assets/plain_physics.cjs').exists(),'Requires extracted Flash assets')
class DirectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_world_isolation_reset_and_inactive(self):
        from games.qwop_flash.fast_runtime import DirectRunner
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
        env=make_tensor_env('qwop-flash',2,config=FlashConfig(backend='direct',workers=2,max_episode_steps=3))
        try:
            initial=env.reset()
            for _ in range(3):outcome=env.step([4,0],active_mask=[True,False])
            self.assertEqual(outcome.terminated.tolist(),[True,False])
            self.assertEqual(outcome.episode_frames.tolist(),[3,0])
            self.assertTrue(torch.equal(initial,outcome.obs))
            self.assertFalse(torch.equal(initial[0],outcome.final_obs[0]))
        finally:env.close()

    def test_native_landing_and_fallen_after_jump_termination_distinction(self):
        from games.qwop_flash.fast_runtime import DirectRunner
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



if __name__=='__main__':unittest.main()
