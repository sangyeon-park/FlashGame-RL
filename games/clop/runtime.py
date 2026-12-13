"""Synchronous CLOP batches in an owned, never activated Ruffle desktop."""
import json
import os
from pathlib import Path
import socket
import struct
import tempfile

import numpy as np

from games.qwop.flash.runtime import FlashRunner, HiddenRuffle
from .build import ROOT, SHA256

OBSERVATION_DIM = 358


class ClopRunner(FlashRunner):
    """Reuse only QWOP's byte transport/process cleanup, never its game physics."""
    def __init__(self, num_envs, *, limit=18000, autoreset=True, reference=False, log_dir=None,
                 movie=None, movie_sha256=None):
        from runtime.paths import resource_path
        if os.name != 'nt':
            raise RuntimeError('The CLOP Ruffle backend currently requires Windows')
        self.num_envs, self.autoreset = num_envs, autoreset
        self.process = self.connection = None
        self.directory = Path(log_dir or tempfile.mkdtemp(prefix='clop-flash-'))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.log = self.directory/'ruffle.log'
        custom_movie = movie is not None
        movie = Path(movie) if custom_movie else ROOT/'assets/training.swf'
        if not movie.exists():
            raise RuntimeError('Missing CLOP simulator: python -m games.clop.build')
        metadata = json.loads((ROOT/'assets/provenance.json').read_text(encoding='utf-8'))
        import hashlib
        expected = movie_sha256 if custom_movie else metadata['training_sha256']
        if (metadata['original_sha256'] != SHA256 or expected is None or
                hashlib.sha256(movie.read_bytes()).hexdigest() != expected):
            raise RuntimeError('CLOP movie provenance mismatch; rebuild before use')
        if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest
               for name, digest in metadata['source_sha256'].items()):
            raise RuntimeError('CLOP bridge source changed; python -m games.clop.build')
        emulator = resource_path('RL/emulator/ruffle.exe')
        if not emulator.exists():
            raise RuntimeError(f'Ruffle desktop executable is required: {emulator}')
        server = socket.socket()
        server.bind(('127.0.0.1', 0))
        server.listen(1)
        server.settimeout(90)
        port = server.getsockname()[1]
        args = [emulator, movie, '--width', '320', '--height', '240', '--volume', '0',
            '--storage', 'memory', '--no-gui', '--frame-rate', '1000',
            '--max-execution-duration', '120', '--socket-allow', f'127.0.0.1:{port}',
            '--tcp-connections', 'deny', '--open-url-mode', 'deny',
            '-P', f'rlPort={port}', '-P', f'rlLimit={limit}', '-P', f'rlReference={int(reference)}']
        try:
            self.process = HiddenRuffle(args, self.log)
            self.connection, _ = server.accept()
            self.connection.settimeout(120)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.initial = self._observations(self.request(struct.pack('<III', 0, num_envs, int(autoreset))))
        except BaseException as error:
            self.close()
            detail = self.log.read_text(encoding='utf-8', errors='replace')[-6000:] if self.log.exists() else ''
            raise RuntimeError(f'CLOP startup failed: {error}\n{detail}') from error
        finally:
            server.close()

    def _observations(self, reply):
        count, = struct.unpack_from('<I', reply)
        if count != self.num_envs or len(reply) != 4 + count*OBSERVATION_DIM*4:
            raise RuntimeError(f'Invalid CLOP observation packet: {count}, {len(reply)}')
        obs = np.frombuffer(reply, dtype='<f4', offset=4).reshape(count, OBSERVATION_DIM).copy()
        if not np.isfinite(obs).all():
            raise RuntimeError('Nonfinite CLOP initial state')
        return obs

    def reset(self):
        return self._observations(self.request(struct.pack('<II', 2, self.num_envs)))

    def step(self, actions, active=None):
        actions = np.asarray(actions)
        if (actions.shape != (self.num_envs,) or not np.issubdtype(actions.dtype, np.integer)
                or np.any((actions < 0) | (actions > 15))):
            raise ValueError('Expected one H/J/K/L key mask 0..15 per CLOP environment')
        active = np.ones(self.num_envs, dtype=np.uint8) if active is None else np.asarray(active)
        if active.shape != (self.num_envs,) or np.any((active != 0) & (active != 1)):
            raise ValueError('Expected a boolean CLOP active mask')
        pairs = np.column_stack((actions, active)).astype(np.uint8)
        reply = self.request(struct.pack('<I', 1) + pairs.tobytes())
        return self._transition(reply)

    def _transition(self, reply):
        count, = struct.unpack_from('<I', reply)
        if count != self.num_envs:
            raise RuntimeError('CLOP response count changed')
        obs = np.empty((count, OBSERVATION_DIM), dtype=np.float32)
        final = np.empty_like(obs)
        stats = np.empty((count, 9), dtype=np.float32)
        offset = 4
        for i in range(count):
            stats[i] = np.frombuffer(reply, dtype='<f4', count=9, offset=offset)
            offset += 36
            final[i] = np.frombuffer(reply, dtype='<f4', count=OBSERVATION_DIM, offset=offset)
            offset += 4*OBSERVATION_DIM
            reset = reply[offset]
            offset += 1
            if reset not in (0, 1):
                raise RuntimeError('Invalid CLOP reset flag')
            if reset:
                obs[i] = np.frombuffer(reply, dtype='<f4', count=OBSERVATION_DIM, offset=offset)
                offset += 4*OBSERVATION_DIM
            else:
                obs[i] = final[i]
        if offset != len(reply) or not all(np.isfinite(x).all() for x in (obs, final, stats)):
            raise RuntimeError('Malformed/nonfinite CLOP transition')
        return obs, final, stats
