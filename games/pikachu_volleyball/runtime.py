"""One owned Node process per batch; one IPC exchange per joint frame."""
import base64
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading

import numpy as np

from games.pikachu_volleyball.fetch import verify_assets


def _unpack(value):
    """Turn a packed observation block (base64 little-endian float64) into an array."""
    if isinstance(value, dict) and 'f64' in value:
        return np.frombuffer(base64.b64decode(value['f64']), dtype='<f8').reshape(value['shape'])
    return value


class NodeSimulator:
    def __init__(self, count, max_rally_frames, *, module='simulator.mjs', options=None):
        verify_assets()
        node = os.environ.get('FLASHGAME_NODE') or shutil.which('node')
        if not node:
            raise FileNotFoundError('Node.js is required; put node on PATH or set FLASHGAME_NODE')
        self.closed = False
        self.process = subprocess.Popen(
            [node, str(Path(__file__).with_name(module))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        self.messages, self.errors = queue.Queue(), []
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.stderr_reader = threading.Thread(target=self._read_errors, daemon=True)
        self.stderr_reader.start()
        try:
            self.call(op='init', count=count, options=dict(max_rally_frames=max_rally_frames, **(options or {})))
        except BaseException:
            self.close()
            raise

    def _read(self):
        for line in self.process.stdout:
            self.messages.put(line)
        self.messages.put(None)

    def _read_errors(self):
        for line in self.process.stderr:
            self.errors.append(line)
            self.errors[:] = self.errors[-30:]

    def call(self, **message):
        if self.closed:
            raise RuntimeError('Pikachu runtime is closed')
        self.process.stdin.write(json.dumps(message, separators=(',', ':'))+'\n')
        self.process.stdin.flush()
        try:
            line = self.messages.get(timeout=30)
        except queue.Empty as error:
            self.close()
            raise TimeoutError('Pikachu Node runtime did not reply within 30 seconds') from error
        if line is None:
            raise RuntimeError('Pikachu Node runtime exited: '+''.join(self.errors))
        response = json.loads(line)
        if 'error' in response:
            raise RuntimeError(response['error'])
        result = _unpack(response.get('result', response))
        if isinstance(result, dict) and 'observations' in result:
            result['observations'] = _unpack(result['observations'])
        return result

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.reader.join(timeout=2)
        self.stderr_reader.join(timeout=2)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()
