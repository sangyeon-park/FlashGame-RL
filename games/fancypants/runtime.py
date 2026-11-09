"""Batch of Fancy Pants games in a Node worker running the headless AVM1 engine."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np

from games.qwop_flash.fast_runtime import DirectRunner as PipeTransport

ROOT = Path(__file__).resolve().parent
OBSERVATION_DIM = 1127
STATS = ('reward', 'terminated', 'truncated', 'steps', 'episode_return', 'progress', 'score', 'success',
         'rank', 'lives', 'frames', 'health')
ACTIONS = 18
REWARD_MODES = ('route', 'explore', 'route_explore', 'route_count')  # env_core.cjs REWARD_MODES, by index


def node_executable():
    node = os.environ.get('FLASHGAME_NODE') or shutil.which('node')
    if not node:
        raise RuntimeError('Node.js is required for Fancy Pants (set FLASHGAME_NODE)')
    return node


class FancyRunner(PipeTransport):
    def __init__(self, num_envs, *, max_steps=9000, action_repeat=2, seed=1, autoreset=True, stall_steps=450, reward_mode='route', log_dir=None):
        self.num_envs, self.autoreset = num_envs, autoreset
        self.connection = self.process = None
        node = node_executable()
        self.directory = Path(log_dir or tempfile.mkdtemp(prefix='fancypants-'))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.log = open(self.directory/'stderr.log', 'wb')
        self.process = subprocess.Popen([node, str(ROOT/'worker.cjs')], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, bufsize=0, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        try:
            self.initial = self._observations(self.request(struct.pack('<IIIIIIII', 0, num_envs, int(autoreset),
                max_steps, action_repeat, seed & 0xffffffff, stall_steps, REWARD_MODES.index(reward_mode))))
        except BaseException:
            self.close()
            raise

    def _observations(self, reply):
        count, = struct.unpack_from('<I', reply)
        if count != self.num_envs or len(reply) != 4 + count*OBSERVATION_DIM*4:
            raise RuntimeError(f'Invalid Fancy Pants observation packet: {count}, {len(reply)}')
        return np.frombuffer(reply, dtype='<f4', offset=4).reshape(count, OBSERVATION_DIM).copy()

    def reset(self, seeds=None):
        seeds = np.zeros(self.num_envs, dtype='<u4') if seeds is None else np.asarray(seeds, dtype='<u4')
        return self._observations(self.request(struct.pack('<I', 2)+seeds.tobytes()))

    def reseed(self, seed):
        return self._observations(self.request(struct.pack('<II', 4, seed & 0xffffffff)))

    def step(self, actions, active=None):
        actions = np.asarray(actions)
        if (actions.shape != (self.num_envs,) or not np.issubdtype(actions.dtype, np.integer)
                or np.any((actions < 0) | (actions >= ACTIONS))):
            raise ValueError(f'Expected one action 0..{ACTIONS-1} per Fancy Pants environment')
        active = np.ones(self.num_envs, dtype=np.uint8) if active is None else np.asarray(active)
        pairs = np.column_stack((actions, active)).astype(np.uint8)
        reply = self.request(struct.pack('<I', 1)+pairs.tobytes())
        count, = struct.unpack_from('<I', reply)
        if count != self.num_envs:
            raise RuntimeError('Fancy Pants response count changed')
        obs = np.empty((count, OBSERVATION_DIM), dtype=np.float32)
        final = np.empty_like(obs)
        stats = np.empty((count, len(STATS)), dtype=np.float32)
        offset = 4
        for i in range(count):
            stats[i] = np.frombuffer(reply, dtype='<f4', count=len(STATS), offset=offset)
            offset += 4*len(STATS)
            final[i] = np.frombuffer(reply, dtype='<f4', count=OBSERVATION_DIM, offset=offset)
            offset += 4*OBSERVATION_DIM
            reset = reply[offset]
            offset += 1
            if reset:
                obs[i] = np.frombuffer(reply, dtype='<f4', count=OBSERVATION_DIM, offset=offset)
                offset += 4*OBSERVATION_DIM
            else:
                obs[i] = final[i]
        if offset != len(reply) or not all(np.isfinite(x).all() for x in (obs, final, stats)):
            raise RuntimeError('Malformed/nonfinite Fancy Pants transition')
        return obs, final, stats

    def masks(self, env):
        reply = self.request(struct.pack('<II', 3, env))
        n, seed = struct.unpack_from('<II', reply)
        return seed, list(reply[8:8+n])

    def close(self):
        try:
            super().close()
        finally:
            if getattr(self, 'log', None):
                self.log.close()
