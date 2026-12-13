"""Binary-pipe worker for the SWF-derived direct simulator."""
from runtime.paths import node_executable
from pathlib import Path
import os
import math
import shutil
import struct
import subprocess
import numpy as np
from .runtime import FlashRunner


class DirectRunner(FlashRunner):
    def __init__(self,num_envs,*,limit=7500,autoreset=True,log_dir=None,target_speed=3.0):
        if not math.isfinite(target_speed) or target_speed <= 0:
            raise ValueError('target_speed must be finite and positive')
        self.num_envs=num_envs
        self.connection=None
        self.process=None
        node=node_executable()
        if node is None:raise RuntimeError('Node.js is required for the direct Flash simulator')
        self.process=subprocess.Popen([node,str(Path(__file__).with_name('fast_worker.cjs')),str(limit),str(target_speed)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,bufsize=0)
        try:
            reply=self.request(struct.pack('<III',0,num_envs,int(autoreset)))
            count,=struct.unpack_from('<I',reply)
            if count!=num_envs or len(reply)!=4+288*4*num_envs:raise RuntimeError('Invalid direct initialization')
            self.initial=np.frombuffer(reply,dtype='<f4',offset=4).reshape(num_envs,288).copy()
        except BaseException:
            self.close();raise

    def _receive(self,size):
        result=bytearray(size);view=memoryview(result);offset=0
        while offset<size:
            count=self.process.stdout.readinto(view[offset:])
            if not count:raise ConnectionError('Direct simulator disconnected')
            offset+=count
        return result

    def request(self,data):
        self.process.stdin.write(struct.pack('<I',len(data))+data)
        self.process.stdin.flush()
        size,=struct.unpack('<I',self._receive(4))
        if size==0xffffffff:
            length,=struct.unpack('<I',self._receive(4))
            raise RuntimeError(self._receive(length).decode('utf-8',errors='replace'))
        if size>128*1024*1024:raise RuntimeError('Invalid direct packet length')
        return self._receive(size)

    def close(self):
        if self.process is None:return
        process,self.process=self.process,None
        if process.stdin:process.stdin.close()
        try:process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.terminate();process.wait(timeout=5)
        if process.stdout:process.stdout.close()
