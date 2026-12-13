"""Batch of one Korean flash game in a Node worker running the headless AVM1 engine (games/kflash)."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np

from games.qwop.flash.fast_runtime import DirectRunner as PipeTransport

ROOT = Path(__file__).resolve().parent
GAMES_DIR = ROOT.parent
STATS = ('reward', 'terminated', 'truncated', 'steps', 'episode_return', 'progress', 'score', 'success', 'frames', 'halted')

# Static facts per game (checked against games/<id>/game.cjs by the tests).
GAMES = {
    'ramen': dict(title='슈의 라면가게', swf='ramen/assets/RamenShop.swf', observation_dim=86, actions=14, fps=12, max_steps=2000,
                  sha256='d4cab60d8e52fb5008d4256dadf7fe85c78135f85a2423d733850ae3fee894d7'),
    'mandu': dict(title='고향만두', swf='mandu/assets/GohyangMandu.swf', observation_dim=59, actions=17, fps=12, max_steps=300,
                  sha256='9603b38230b0fde3810b53e260a17c262b38535611b71d7068564cdab2c9bcbb'),
    'nunbit': dict(title='눈빛보내기 1', swf='nunbit/assets/Nunbit1.swf', observation_dim=96, actions=12, fps=18, max_steps=2000,
                   sync_frame=2, sha256='e2f2c0c1ddbef88f539fa9ad0b8249a516ab98a8a56698a5cb0ac078b1f2fcfa'),
    # Imports its title/result art from Hangame (ImportAssets); the page clock runs (date_mode 'clock'),
    # timer_field: index of getTimer() in the trace line (after S<tick>), used to align the launch;
    # launch_ticks: the launch the training environment runs (games/jukrim/game.cjs LAUNCH_TICKS).
    'jukrim': dict(title='죽림고수', swf='jukrim/assets/Jukrim.swf', observation_dim=80, actions=9, fps=30, max_steps=5000,
                   date_mode='clock', timer_field=1, launch_ticks=10,
                   remote_files={'http://images.hangame.co.kr/static/flash/flashgame/game/lang/gosu_RES.swf':
                                 'jukrim/assets/original/hangame/gosu_RES.swf'},
                   sha256='9c5d9112caca7a9f0bf6f5b1d5cdb2b3849a3bf6f5682a4d6a6af35127b16151'),
    # SWF4: the harness ticker is a timeline sprite from root frame 2 (no onEnterFrame before SWF6).
    'gogi': dict(title='줌마의 고기굽기', swf='gogi/assets/Gogi.swf', observation_dim=169, actions=21, fps=20, max_steps=3000,
                 sync_frame=2, sha256='1816b76a8cb51ab149660b493c0577b5cbc5a3adc5333e8f6cd67dd62356b36a'),
    # SWF4 linear story: the only decision is when to press each scene's "next" button. stream_sync: a
    # root timeline MP3 stream, so Ruffle web holds a frame now and then to follow the audio clock.
    'lemonade': dict(title='레모네이드 팔기', swf='lemonade/assets/Lemonade.swf', observation_dim=23, actions=2, fps=12, max_steps=600,
                     sync_frame=2, stream_sync=True, sha256='f6dd8b956c4cd5d323e540dce148ec00f9438f0035bfbbf8c1d7356d42256590'),
}


def node_executable():
    node = os.environ.get('FLASHGAME_NODE') or shutil.which('node')
    if not node:
        raise RuntimeError('Node.js is required for the Korean flash games (set FLASHGAME_NODE)')
    return node


def game_info(game):
    if game not in GAMES:
        raise ValueError(f'Unknown kflash game {game!r}; choose from {tuple(GAMES)}')
    return GAMES[game]


class KFlashRunner(PipeTransport):
    def __init__(self, game, num_envs, *, max_steps=2000, seed=1, autoreset=True, log_dir=None):
        info = game_info(game)
        self.game, self.num_envs, self.autoreset = game, num_envs, autoreset
        self.observation_dim, self.actions = info['observation_dim'], info['actions']
        self.connection = self.process = None
        self.directory = Path(log_dir or tempfile.mkdtemp(prefix=f'kflash-{game}-'))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.log = open(self.directory/'stderr.log', 'wb')
        self.process = subprocess.Popen([node_executable(), str(ROOT/'worker.cjs')], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, bufsize=0, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        try:
            self.initial = self._observations(self.request(
                struct.pack('<IIIII', 0, num_envs, int(autoreset), max_steps, seed & 0xffffffff) + game.encode()))
        except BaseException:
            self.close()
            raise

    def _observations(self, reply):
        count, = struct.unpack_from('<I', reply)
        if count != self.num_envs or len(reply) != 4 + count*self.observation_dim*4:
            raise RuntimeError(f'Invalid {self.game} observation packet: {count}, {len(reply)}')
        return np.frombuffer(reply, dtype='<f4', offset=4).reshape(count, self.observation_dim).copy()

    def reset(self, seeds=None):
        seeds = np.zeros(self.num_envs, dtype='<u4') if seeds is None else np.asarray(seeds, dtype='<u4')
        return self._observations(self.request(struct.pack('<I', 2)+seeds.tobytes()))

    def reseed(self, seed):
        return self._observations(self.request(struct.pack('<II', 4, seed & 0xffffffff)))

    def step(self, actions, active=None):
        actions = np.asarray(actions)
        if (actions.shape != (self.num_envs,) or not np.issubdtype(actions.dtype, np.integer)
                or np.any((actions < 0) | (actions >= self.actions))):
            raise ValueError(f'Expected one action 0..{self.actions-1} per {self.game} environment')
        active = np.ones(self.num_envs, dtype=np.uint8) if active is None else np.asarray(active)
        pairs = np.column_stack((actions, active)).astype(np.uint8)
        reply = self.request(struct.pack('<I', 1)+pairs.tobytes())
        count, = struct.unpack_from('<I', reply)
        if count != self.num_envs:
            raise RuntimeError('kflash response count changed')
        d = self.observation_dim
        obs = np.empty((count, d), dtype=np.float32)
        final = np.empty_like(obs)
        stats = np.empty((count, len(STATS)), dtype=np.float32)
        offset = 4
        for i in range(count):
            stats[i] = np.frombuffer(reply, dtype='<f4', count=len(STATS), offset=offset)
            offset += 4*len(STATS)
            final[i] = np.frombuffer(reply, dtype='<f4', count=d, offset=offset)
            offset += 4*d
            reset = reply[offset]
            offset += 1
            if reset:
                obs[i] = np.frombuffer(reply, dtype='<f4', count=d, offset=offset)
                offset += 4*d
            else:
                obs[i] = final[i]
        if offset != len(reply) or not all(np.isfinite(x).all() for x in (obs, final, stats)):
            raise RuntimeError(f'Malformed/nonfinite {self.game} transition')
        return obs, final, stats

    def events(self, env):
        """{seed, frames, schedule} of one environment's current episode, for the Ruffle replay."""
        return json.loads(bytes(self.request(struct.pack('<II', 3, env))).decode('utf-8'))

    def close(self):
        try:
            super().close()
        finally:
            if getattr(self, 'log', None):
                self.log.close()
