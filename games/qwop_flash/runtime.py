"""Private-desktop Ruffle process and synchronous binary Flash bridge."""
from pathlib import Path
import ctypes
import json
import os
import socket
import struct
import subprocess
import tempfile
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parent


class HiddenRuffle:
    """Run only this owned movie on a separate, never activated desktop."""
    def __init__(self, args, log):
        import win32api
        import win32con
        import win32process
        import msvcrt
        self._api = win32api
        self._user = ctypes.WinDLL('user32', use_last_error=True)
        self._user.CreateDesktopW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
        self._user.CreateDesktopW.restype = ctypes.c_void_p
        self._user.CloseDesktop.argtypes = [ctypes.c_void_p]
        name = 'qwop-flash-'+uuid.uuid4().hex
        self.desktop = self._user.CreateDesktopW(name, None, None, 0, 0x10000000, None)
        if not self.desktop:
            raise ctypes.WinError(ctypes.get_last_error())
        startup = win32process.STARTUPINFO()
        startup.lpDesktop = name
        startup.dwFlags = win32con.STARTF_USESHOWWINDOW | win32con.STARTF_USESTDHANDLES
        startup.wShowWindow = win32con.SW_HIDE
        self.log = open(log, 'wb')
        self.stdin = open(os.devnull, 'rb')
        startup.hStdOutput = startup.hStdError = msvcrt.get_osfhandle(self.log.fileno())
        startup.hStdInput = msvcrt.get_osfhandle(self.stdin.fileno())
        os.set_handle_inheritable(startup.hStdOutput, True)
        os.set_handle_inheritable(startup.hStdInput, True)
        environment = dict(os.environ, RUST_LOG='warn,avm_trace=info', RUST_LOG_STYLE='never')
        try:
            self.process, thread, self.pid, _ = win32process.CreateProcess(None,
                subprocess.list2cmdline([str(x) for x in args]), None, None,
                True, win32con.CREATE_NO_WINDOW, environment, str(ROOT), startup)
            thread.Close()
        except BaseException:
            self.log.close(); self.stdin.close()
            self._user.CloseDesktop(self.desktop)
            raise

    def close(self):
        if getattr(self, 'process', None) is None:
            return
        import win32event
        if win32event.WaitForSingleObject(self.process, 0) == 258:
            self._api.TerminateProcess(self.process, 0)
            win32event.WaitForSingleObject(self.process, 10000)
        self.process.Close()
        self.process = None
        self.log.close(); self.stdin.close()
        self._user.CloseDesktop(self.desktop)


class FlashRunner:
    def __init__(self, num_envs, *, limit=7500, autoreset=True, movie=None, log_dir=None):
        from runtime.paths import resource_path
        self.num_envs, self.autoreset = num_envs, autoreset
        self.process = self.connection = None
        self.directory = Path(log_dir or tempfile.mkdtemp(prefix='qwop-flash-'))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.log = self.directory/'ruffle.log'
        movie = Path(movie or ROOT/'assets/training.swf')
        if not movie.exists():
            raise RuntimeError('Missing Flash training movie: python -m games.qwop_flash.build')
        server = socket.socket()
        server.bind(('127.0.0.1', 0))
        server.listen(1)
        server.settimeout(35)
        port = server.getsockname()[1]
        args = [resource_path('RL/emulator/ruffle.exe'), movie,
                '--width','320','--height','200','--volume','0','--storage','memory',
                '--no-gui','--frame-rate','1000','--max-execution-duration','60',
                '--socket-allow',f'127.0.0.1:{port}', '--tcp-connections','deny',
                '--open-url-mode','deny', '-P',f'rlPort={port}', '-P',f'rlLimit={limit}']
        try:
            self.process = HiddenRuffle(args, self.log)
            self.connection, _ = server.accept()
            self.connection.settimeout(120)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            result = self.request(struct.pack('<III',0,num_envs,int(autoreset)))
            count, = struct.unpack_from('<I', result)
            if count != num_envs or len(result) != 4+4*288*num_envs:
                raise RuntimeError(f'Invalid initial Flash batch: {count}, {len(result)}')
            self.initial = np.frombuffer(result, dtype='<f4', offset=4).reshape(count,288).copy()
        except BaseException as error:
            self.close()
            detail = self.log.read_text(encoding='utf-8', errors='replace')[-6000:] if self.log.exists() else ''
            raise RuntimeError(f'Flash startup failed: {error}\n{detail}') from error
        finally:
            server.close()

    def _receive(self, size):
        buffer = bytearray(size)
        view = memoryview(buffer)
        offset = 0
        while offset < size:
            count = self.connection.recv_into(view[offset:])
            if not count:
                raise ConnectionError('Flash process disconnected')
            offset += count
        return buffer

    def request(self, data):
        self.connection.sendall(struct.pack('<I',len(data))+data)
        size, = struct.unpack('<I', self._receive(4))
        if size == 0xffffffff:
            error_size, = struct.unpack('<I', self._receive(4))
            raise RuntimeError(self._receive(error_size).decode('utf-8',errors='replace'))
        if size > 128*1024*1024:
            raise RuntimeError('Invalid Flash packet length')
        return self._receive(size)

    def reset(self):
        result = self.request(struct.pack('<II',2,self.num_envs))
        return np.frombuffer(result, dtype='<f4', offset=4).reshape(self.num_envs,288).copy()

    def step(self, actions, active=None):
        actions = np.asarray(actions)
        if actions.shape != (self.num_envs,) or not np.issubdtype(actions.dtype,np.integer) or np.any((actions<0)|(actions>15)):
            raise ValueError('Expected one native key mask 0..15 per environment')
        active = np.ones(self.num_envs,dtype=np.uint8) if active is None else np.asarray(active,dtype=np.uint8)
        pairs = np.empty((self.num_envs,2),dtype=np.uint8)
        pairs[:,0],pairs[:,1] = actions,active
        reply = self.request(struct.pack('<I',1)+pairs.tobytes())
        count, = struct.unpack_from('<I', reply)
        if count != self.num_envs:
            raise RuntimeError('Flash response count changed')
        obs = np.empty((count,288),dtype=np.float32)
        final = np.empty_like(obs)
        stats = np.empty((count,9),dtype=np.float32)
        offset = 4
        for i in range(count):
            stats[i] = np.frombuffer(reply,dtype='<f4',count=9,offset=offset)
            offset += 36
            final[i] = np.frombuffer(reply,dtype='<f4',count=288,offset=offset)
            offset += 4*288
            reset = reply[offset]
            offset += 1
            if reset:
                obs[i] = np.frombuffer(reply,dtype='<f4',count=288,offset=offset)
                offset += 4*288
            else:
                obs[i] = final[i]
        if offset != len(reply) or not np.isfinite(obs).all() or not np.isfinite(stats).all():
            raise RuntimeError('Malformed/nonfinite Flash state')
        return obs,final,stats

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            self.process.close()
            self.process = None
