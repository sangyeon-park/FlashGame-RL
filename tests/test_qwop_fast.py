"""Cross-backend transitions, ownership and worker failure diagnostics."""

from runtime.paths import PROJECT_ROOT, resource_path
import json
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from configs.schema import EnvConfig
from envs.qwop.html.backends import VectorQWOPReferenceEnv
from envs.qwop.html.env import VectorQWOPEnv
from envs.qwop.html.state import ObservationEnv

CONFIG = EnvConfig(**json.loads((resource_path('RL/qwop_completion_time_env.json')).read_text()))


class FastQWOPTests(unittest.TestCase):
    def test_all_masks_and_persistent_limits_match_reference(self):
        fast=VectorQWOPEnv(16,CONFIG,'cpu')
        ref=ObservationEnv(VectorQWOPReferenceEnv(16,CONFIG,'cpu'),CONFIG)
        self.addCleanup(fast.close);self.addCleanup(ref.close)
        self.assertTrue(torch.equal(fast.reset(),ref.reset()))
        for frame in range(180):
            actions=torch.arange(16) if frame<90 else torch.zeros(16,dtype=torch.long)
            a,b=fast.step(actions),ref.step(actions)
            for key in ['obs','rewards','terminated','truncated','episode_frames','episode_distance',
                        'episode_returns','episode_success','episode_score','velocity']:
                torch.testing.assert_close(getattr(a,key),getattr(b,key),rtol=1e-5,atol=1e-6,
                                           msg=f'{key} at frame {frame}')
            if a.terminated.any():
                self.assertIsNotNone(a.final_obs)
            else:
                self.assertIsNone(a.final_obs)

    def test_random_sequences_truncations_and_storage_ownership(self):
        cfg=replace(CONFIG,max_episode_steps=37)
        fast=VectorQWOPEnv(4,cfg,'cpu');ref=ObservationEnv(VectorQWOPReferenceEnv(4,cfg,'cpu'),cfg)
        self.addCleanup(fast.close);self.addCleanup(ref.close)
        rng=np.random.default_rng(14)
        first=fast.reset();saved=first.clone();ref.reset()
        for frame in range(200):
            actions=torch.from_numpy(rng.integers(0,16,4))
            a,b=fast.step(actions),ref.step(actions)
            torch.testing.assert_close(a.obs,b.obs,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(a.rewards,b.rewards,rtol=1e-5,atol=1e-6)
            self.assertTrue(torch.equal(a.truncated,b.truncated))
            if a.final_obs is not None:
                torch.testing.assert_close(a.final_obs[a.truncated],b.final_obs[b.truncated],rtol=1e-5,atol=1e-6)
        self.assertTrue(torch.equal(first,saved))
        old=a.obs.clone();fast.reset();self.assertTrue(torch.equal(a.obs,old))
        fast.close();self.assertTrue(torch.equal(a.obs,old))
        with self.assertRaisesRegex(RuntimeError,'closed'):fast.reset()

    def test_worker_exit_has_exit_code(self):
        env=VectorQWOPReferenceEnv(1,CONFIG,'cpu');self.addCleanup(env.close)
        env.process.kill();env.process.wait()
        with self.assertRaisesRegex(RuntimeError,'exited with code='):
            env.step(torch.tensor([0]))


if __name__=='__main__':unittest.main()
