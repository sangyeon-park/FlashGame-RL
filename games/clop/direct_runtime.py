"""Original-source CLOP over a fixed Node worker; no Flash renderer."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from games.qwop_flash.fast_runtime import DirectRunner as PipeTransport
from .runtime import ClopRunner
from .build import ROOT, SHA256


class DirectRunner(PipeTransport):
    _observations=ClopRunner._observations
    reset=ClopRunner.reset
    step=ClopRunner.step
    _transition=ClopRunner._transition

    def __init__(self,num_envs,*,limit=18000,autoreset=True,log_dir=None,math='desktop'):
        if os.name!='nt':raise RuntimeError('Direct CLOP currently requires the validated Windows CRT math backend')
        self.num_envs,self.autoreset=num_envs,autoreset
        self.connection=self.process=None
        provenance=ROOT/'assets/direct_provenance.json'
        if not provenance.exists():
            raise RuntimeError('Build direct CLOP first: python -m games.clop.prepare_direct')
        self.provenance=json.loads(provenance.read_text(encoding='utf-8'))
        if self.provenance['original_swf_sha256']!=SHA256:
            raise RuntimeError('CLOP direct original provenance mismatch')
        for name,digest in self.provenance['generated_sha256'].items():
            if hashlib.sha256((ROOT/'assets'/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError(f'CLOP generated asset changed: {name}; rebuild direct assets')
        node=os.environ.get('FLASHGAME_NODE') or shutil.which('node')
        if not node:raise RuntimeError('Node.js is required for direct CLOP')
        self.directory=Path(log_dir or tempfile.mkdtemp(prefix='clop-direct-'))
        self.directory.mkdir(parents=True,exist_ok=True)
        self.log=open(self.directory/'stderr.log','wb')
        # desktop: Ruffle desktop's Windows UCRT; web: Ruffle web's wasm Rust libm (sin/cos/acos).
        if math not in ('desktop','web'):raise ValueError('CLOP math must be desktop or web')
        self.process=subprocess.Popen([node,str(ROOT/'direct_worker.cjs'),str(limit)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,bufsize=0,env=dict(os.environ,CLOP_MATH=math),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        try:self.initial=self._observations(self.request(struct.pack('<III',0,num_envs,int(autoreset))))
        except BaseException:
            self.close();raise

    def close(self):
        try:super().close()
        finally:
            if getattr(self,'log',None):self.log.close()

    def begin_controls(self,actions,active):
        import numpy as np
        pairs=np.column_stack((actions,active)).astype(np.uint8)
        reply=self.request(struct.pack('<I',10)+pairs.tobytes())
        count,=struct.unpack_from('<I',reply)
        if count!=self.num_envs or len(reply)!=4+36*8*count:
            raise RuntimeError('Malformed CLOP GPU control input')
        return np.frombuffer(reply,dtype='<f8',offset=4).reshape(count,36).copy()

    def finish_controls(self,controls):
        return self._transition(self.request(struct.pack('<I',11)+controls.astype('<f8',copy=False).tobytes()))
