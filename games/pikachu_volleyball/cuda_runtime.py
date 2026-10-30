"""NVRTC + CUDA Driver bridge on PyTorch-owned memory and current streams.

No nvcc, compiler subprocess, host copies, extra allocator, or Python CUDA package.
Compilation happens once per device context/source in this process. NVRTC is
provided by CUDA-enabled PyTorch wheels (or a CUDA toolkit).
"""
import ctypes as C
import ctypes.util
from functools import lru_cache
import os
from pathlib import Path

import torch


def _library():
    folder = Path(torch.__file__).parent/'lib'
    patterns = ('nvrtc64_*.dll',) if os.name == 'nt' else ('libnvrtc.so*',)
    candidates = [p for pattern in patterns for p in folder.glob(pattern) if '.alt.' not in p.name]
    if os.name != 'nt':
        candidates += list(folder.parent.parent.glob('nvidia/cuda_nvrtc/lib/libnvrtc.so*'))
    for candidate in candidates:
        try:
            return C.CDLL(str(candidate))
        except OSError:
            pass
    name = C.util.find_library('nvrtc')
    if name:
        return C.CDLL(name)
    raise RuntimeError('CUDA backend requires NVRTC from CUDA-enabled PyTorch or the CUDA toolkit')


def _function(library, name, arguments):
    function = getattr(library, name)
    function.argtypes, function.restype = arguments, C.c_int
    return function


class CudaModule:
    def __init__(self, source, device, *, block_size=128):
        if type(block_size) is not int or not 1<=block_size<=1024:
            raise ValueError('CUDA block_size must be an integer in 1..1024')
        self.block_size=block_size
        self.device = torch.device(device)
        torch.cuda.init()
        self.nvrtc = _library()
        self.driver = C.WinDLL('nvcuda.dll') if os.name == 'nt' else C.CDLL('libcuda.so.1')
        ptr, integer, char = C.c_void_p, C.c_int, C.c_char_p
        create = _function(self.nvrtc,'nvrtcCreateProgram',[C.POINTER(ptr),char,char,integer,ptr,ptr])
        compile_program = _function(self.nvrtc,'nvrtcCompileProgram',[ptr,integer,C.POINTER(char)])
        log_size = _function(self.nvrtc,'nvrtcGetProgramLogSize',[ptr,C.POINTER(C.c_size_t)])
        log_get = _function(self.nvrtc,'nvrtcGetProgramLog',[ptr,ptr])
        ptx_size = _function(self.nvrtc,'nvrtcGetPTXSize',[ptr,C.POINTER(C.c_size_t)])
        ptx_get = _function(self.nvrtc,'nvrtcGetPTX',[ptr,ptr])
        destroy = _function(self.nvrtc,'nvrtcDestroyProgram',[C.POINTER(ptr)])
        self.load = _function(self.driver,'cuModuleLoadData',[C.POINTER(ptr),ptr])
        self.get = _function(self.driver,'cuModuleGetFunction',[C.POINTER(ptr),ptr,char])
        self.launch = _function(self.driver,'cuLaunchKernel',
            [ptr]+[C.c_uint]*7+[ptr,C.POINTER(ptr),ptr])
        self.error_name = _function(self.driver,'cuGetErrorName',[integer,C.POINTER(char)])
        program = ptr()
        self._check(create(C.byref(program),source.encode(),b'pikachu.cu',0,None,None),'nvrtcCreateProgram')
        try:
            major,minor = torch.cuda.get_device_capability(self.device)
            # Integer physics; disable floating contraction for affine observations.
            options = (char*3)(f'--gpu-architecture=compute_{major}{minor}'.encode(),b'--std=c++11',b'--fmad=false')
            result = compile_program(program,len(options),options)
            size = C.c_size_t()
            self._check(log_size(program,C.byref(size)),'nvrtcGetProgramLogSize')
            log = C.create_string_buffer(size.value)
            self._check(log_get(program,log),'nvrtcGetProgramLog')
            if result:
                raise RuntimeError('Pikachu CUDA compilation failed:\n'+log.value.decode(errors='replace'))
            self._check(ptx_size(program,C.byref(size)),'nvrtcGetPTXSize')
            ptx = C.create_string_buffer(size.value)
            self._check(ptx_get(program,ptx),'nvrtcGetPTX')
        finally:
            destroy(C.byref(program))
        self.module = ptr()
        with torch.cuda.device(self.device):
            # Touch PyTorch's primary context before loading our module into it.
            torch.empty(0,device=self.device)
            self._check(self.load(C.byref(self.module),ptx),'cuModuleLoadData',driver=True)
        self.functions = {}

    def _check(self, code, name, *, driver=False):
        if code:
            message = str(code)
            if driver:
                value = C.c_char_p()
                self.error_name(code,C.byref(value))
                if value.value: message = value.value.decode()
            raise RuntimeError(f'{name} failed: {message}')

    def __call__(self, name, count, *arguments):
        with torch.cuda.device(self.device):
            if name not in self.functions:
                function = C.c_void_p()
                self._check(self.get(C.byref(function),self.module,name.encode()),'cuModuleGetFunction',driver=True)
                self.functions[name] = function
            values = []
            stream = torch.cuda.current_stream(self.device)
            for value in arguments:
                if isinstance(value,torch.Tensor):
                    if value.device != self.device or not value.is_contiguous():
                        raise ValueError('Kernel arguments must be contiguous tensors on the module device')
                    value.record_stream(stream)
                    values.append(C.c_void_p(value.data_ptr()))
                elif value is None: values.append(C.c_void_p())
                else: values.append(C.c_int(value))
            params = (C.c_void_p*len(values))(*[C.cast(C.byref(v),C.c_void_p) for v in values])
            self._check(self.launch(self.functions[name],(count+self.block_size-1)//self.block_size,1,1,self.block_size,1,1,0,
                C.c_void_p(stream.cuda_stream),params,None),'cuLaunchKernel',driver=True)


@lru_cache(maxsize=8)
def pikachu_module(device_index, source):
    return CudaModule(source,torch.device('cuda',device_index))
