"""Process isolation, exact Chrome parity, autoresets and worker shutdown."""

from runtime.paths import PROJECT_ROOT, resource_path
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from configs.schema import EnvConfig
from envs.qwop.html.env import VectorQWOPEnv
from envs.qwop.html.backends import VectorChromeQWOPEnv
from envs.qwop.html.state import ObservationEnv

CONFIG = EnvConfig(**json.loads((resource_path('RL/qwop_completion_time_env.json')).read_text()))


class ProcessQWOPTests(unittest.TestCase):
    def pair(self, limit):
        config = replace(CONFIG, max_episode_steps=limit,
            qwop_reward_mode='progress' if limit is None else CONFIG.qwop_reward_mode)
        serial = ObservationEnv(VectorChromeQWOPEnv(17, replace(config,qwop_workers=1), 'cpu'),config)
        self.addCleanup(serial.close)
        pool = VectorQWOPEnv(17, replace(config,qwop_workers=2,qwop_worker_mode='process'), 'cpu')
        self.addCleanup(pool.close)
        return serial, pool

    def check(self, serial, pool, actions):
        a, b = serial.step(actions), pool.step(actions)
        for name, value in vars(a).items():
            other = getattr(b,name)
            if value is None:
                self.assertIsNone(other, name)
            else:
                self.assertTrue(torch.equal(value,other),name)
        np.testing.assert_array_equal(serial._metrics,pool._metrics)
        return a

    def test_uneven_process_shards_random_truncation_reset_and_ownership(self):
        serial, pool = self.pair(37)
        self.assertEqual(len(set(pool.worker_pids)),2)
        self.assertNotIn(os.getpid(),pool.worker_pids)
        first = pool.reset(); saved = first.clone()
        self.assertTrue(torch.equal(serial.reset(),first))
        rng = np.random.default_rng(713)
        for frame in range(160):
            self.check(serial,pool,torch.from_numpy(rng.integers(0,16,17)))
            if frame == 75:
                self.assertTrue(torch.equal(serial.reset(),pool.reset()))
        self.assertTrue(torch.equal(first,saved))
        children = [shard[0] for shard in pool._shards]
        pool.close(); pool.close()
        self.assertTrue(all(p.returncode == 0 for p in children))
        with self.assertRaisesRegex(RuntimeError,'closed'):
            pool.step(torch.zeros(17,dtype=torch.long))

    def test_mixed_falls_and_autoresets_match(self):
        serial,pool = self.pair(None)
        serial.reset();pool.reset();failures = 0
        for frame in range(250):
            result = self.check(serial,pool,torch.arange(17)%16)
            failures += int((result.terminated & ~result.episode_success).sum())
        self.assertGreater(failures,0)

    def test_bad_worker_command_propagates_and_closes_pool(self):
        pool = VectorQWOPEnv(1,replace(CONFIG,qwop_workers=4,qwop_worker_mode='process'),'cpu')
        self.addCleanup(pool.close)
        self.assertEqual(pool.worker_count,1)
        with self.assertRaisesRegex(RuntimeError,'Unknown QWOP process command'):
            pool._dispatch('invalid')
        self.assertTrue(pool._closed)

    def test_completion_reward_native_flags_and_timeout_match_serial(self):
        cfg=replace(CONFIG,qwop_reward_mode='completion_time',max_episode_steps=37)
        serial=ObservationEnv(VectorChromeQWOPEnv(17,replace(cfg,qwop_workers=1),'cpu'),cfg);self.addCleanup(serial.close)
        pool=VectorQWOPEnv(17,replace(cfg,qwop_workers=2,qwop_worker_mode='process'),'cpu');self.addCleanup(pool.close)
        self.assertTrue(torch.equal(serial.reset(),pool.reset()))
        for frame in range(80):self.check(serial,pool,(torch.arange(17)+frame)%16)


if __name__ == '__main__':
    unittest.main()
