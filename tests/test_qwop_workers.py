"""Exact serial/worker parity, uneven shards and mixed terminal batches."""

from runtime.paths import PROJECT_ROOT, resource_path
import json
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from configs.schema import EnvConfig
from envs.qwop.html.backends import VectorChromeQWOPEnv

CONFIG=EnvConfig(**json.loads((resource_path('RL/qwop_completion_time_env.json')).read_text()))

class WorkerQWOPTests(unittest.TestCase):
    def test_uneven_shards_random_masks_truncation_and_ownership(self):
        config=replace(CONFIG,max_episode_steps=37)
        serial=VectorChromeQWOPEnv(17,replace(config,qwop_workers=1),'cpu')
        pool=VectorChromeQWOPEnv(17,replace(config,qwop_workers=4),'cpu')
        self.addCleanup(serial.close);self.addCleanup(pool.close)
        first=pool.reset();saved=first.clone()
        self.assertTrue(torch.equal(serial.reset(),first))
        rng=np.random.default_rng(137)
        for frame in range(160):
            actions=torch.tensor(rng.integers(0,16,17))
            a,b=serial.step(actions),pool.step(actions)
            for name in ['obs','rewards','terminated','truncated','episode_frames',
                         'episode_distance','episode_returns','episode_score','episode_success','velocity']:
                self.assertTrue(torch.equal(getattr(a,name),getattr(b,name)),f'{name} at {frame}')
            np.testing.assert_array_equal(serial._metrics,pool._metrics)
            self.assertEqual(a.final_obs is None,b.final_obs is None)
            if a.final_obs is not None:
                self.assertTrue(torch.equal(a.final_obs[a.truncated],b.final_obs[b.truncated]))
            if frame==75:
                self.assertTrue(torch.equal(serial.reset(),pool.reset()))
        self.assertTrue(torch.equal(first,saved))
        pool.close()
        with self.assertRaisesRegex(RuntimeError,'closed'):pool.reset()

    def test_worker_count_clamps_to_environment_count(self):
        env=VectorChromeQWOPEnv(1,replace(CONFIG,qwop_workers=4),'cpu')
        self.addCleanup(env.close)
        self.assertEqual(env.worker_count,1)

    def test_mixed_falls_and_autoresets_match(self):
        config=replace(CONFIG,max_episode_steps=None,qwop_reward_mode="progress")
        serial=VectorChromeQWOPEnv(17,replace(config,qwop_workers=1),'cpu')
        pool=VectorChromeQWOPEnv(17,replace(config,qwop_workers=2),'cpu')
        self.addCleanup(serial.close);self.addCleanup(pool.close)
        serial.reset();pool.reset();failures=0
        for frame in range(250):
            actions=torch.arange(17)%16
            a,b=serial.step(actions),pool.step(actions)
            self.assertTrue(torch.equal(a.obs,b.obs))
            np.testing.assert_array_equal(serial._metrics,pool._metrics)
            if serial._final is not None:
                np.testing.assert_array_equal(serial._final,pool._final)
            failures+=int((a.terminated & ~a.episode_success).sum())
        self.assertGreater(failures,0)

    def test_worker_exception_propagates(self):
        env=VectorChromeQWOPEnv(4,replace(CONFIG,qwop_workers=4),'cpu')
        self.addCleanup(env.close)
        with self.assertRaisesRegex(RuntimeError,'evaluation failed'):
            env.ctx.eval("qwopPoolRequest(qwopPool[0],{command:'invalid'})")
        self.assertEqual(tuple(env.reset().shape),(4,288))

if __name__=='__main__':unittest.main()
