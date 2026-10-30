"""GPU controller experiment over CPU original-source Nape physics."""
import struct
import time
import numpy as np

from .direct_runtime import DirectRunner
from .cuda_controls import CudaControls


class HybridRunner(DirectRunner):
    def __init__(self,*args,control_device='cuda:0',**kwargs):
        self.controls=CudaControls(control_device)
        self.timing=dict(calls=0,physics_seconds=0.,cuda_controller_with_transfers_seconds=0.,finish_seconds=0.)
        super().__init__(*args,**kwargs)

    def request(self,data):
        command,=struct.unpack_from('<I',data)
        if command!=1:return super().request(data)
        started=time.perf_counter()
        reply=super().request(struct.pack('<I',10)+data[4:])
        self.timing['physics_seconds']+=time.perf_counter()-started
        count,=struct.unpack_from('<I',reply)
        if count!=self.num_envs or len(reply)!=4+36*8*count:
            raise RuntimeError('Malformed CLOP CUDA controller input')
        inputs=np.frombuffer(reply,dtype='<f8',offset=4).reshape(count,36).copy()
        started=time.perf_counter()
        outputs=self.controls(inputs).cpu().numpy()
        self.timing['cuda_controller_with_transfers_seconds']+=time.perf_counter()-started
        if not np.isfinite(outputs).all():raise RuntimeError('Nonfinite CLOP CUDA controller output')
        started=time.perf_counter()
        result=super().request(struct.pack('<I',11)+outputs.astype('<f8',copy=False).tobytes())
        self.timing['finish_seconds']+=time.perf_counter()-started
        self.timing['calls']+=1
        return result
