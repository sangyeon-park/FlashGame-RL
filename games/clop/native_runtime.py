"""Native original-source CLOP worker with the direct_worker.cjs pipe protocol."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from games.qwop_flash.fast_runtime import DirectRunner as PipeTransport
from .runtime import ClopRunner
from .build import ROOT


class NativeRunner(PipeTransport):
    _observations=ClopRunner._observations
    reset=ClopRunner.reset
    step=ClopRunner.step
    _transition=ClopRunner._transition

    def __init__(self,num_envs,*,limit=18000,autoreset=True,log_dir=None,math='desktop'):
        if os.name!='nt':raise RuntimeError('Native CLOP currently requires the validated Windows CRT math backend')
        self.num_envs,self.autoreset=num_envs,autoreset
        self.connection=self.process=None
        base=ROOT/'assets/native'
        provenance=base/'build_provenance.json'
        executable=base/'ClopNative.exe'
        if not provenance.exists() or not executable.exists():
            raise RuntimeError('Build native CLOP first: python -m games.clop.prepare_native')
        self.provenance=json.loads(provenance.read_text(encoding='utf-8'))
        if hashlib.sha256(executable.read_bytes()).hexdigest()!=self.provenance['files']['ClopNative.exe']:
            raise RuntimeError('CLOP native executable changed; rebuild native assets')
        # The native scene is exported from the direct engine; a changed direct build needs a rebuild.
        direct=json.loads((ROOT/'assets/direct_provenance.json').read_text(encoding='utf-8'))
        if direct['generated_sha256']!=self.provenance['direct_generated_sha256']:
            raise RuntimeError('Direct CLOP assets changed after the native build; rebuild native assets')
        self.directory=Path(log_dir or tempfile.mkdtemp(prefix='clop-native-'))
        self.directory.mkdir(parents=True,exist_ok=True)
        self.log=open(self.directory/'stderr.log','wb')
        # desktop: Ruffle desktop's Windows UCRT; web: Ruffle web's wasm Rust libm (sin/cos/acos).
        if math not in ('desktop','web'):raise ValueError('CLOP math must be desktop or web')
        self.process=subprocess.Popen([str(executable),str(limit)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,bufsize=0,env=dict(os.environ,CLOP_MATH=math),
            creationflags=subprocess.CREATE_NO_WINDOW)
        try:self.initial=self._observations(self.request(struct.pack('<III',0,num_envs,int(autoreset))))
        except BaseException:
            self.close();raise

    def close(self):
        try:super().close()
        finally:
            if getattr(self,'log',None):self.log.close()
