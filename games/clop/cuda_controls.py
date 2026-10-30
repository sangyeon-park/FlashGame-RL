"""Experimental GPU Horse controller; Nape contact/constraint physics stays CPU.

This is an explicit hybrid experiment, not a GPU Nape implementation. It ports
the original Effector.update, Horse.calculateAngles and Horse.reach arithmetic.
"""
from functools import lru_cache
import json
from pathlib import Path

import torch
from games.pikachu_volleyball.cuda_runtime import CudaModule


@lru_cache(maxsize=4)
def module(device_index, table_text):
    tables=json.loads(table_text)
    declaration='\n'.join('__device__ __constant__ double '+key.upper()+'[68]={'+
        ','.join(repr(float(v)) for row in tables[key] for v in row)+'};' for key in ('front','back'))
    source=declaration+r'''
extern "C" __global__ void clop_controls(const double *inputs,double *outputs,int count){
 const int world=blockIdx.x*blockDim.x+threadIdx.x;if(world>=count)return;
 const double *x=inputs+world*36;double *out=outputs+world*32;
 const int mask=(int)x[33],previous=(int)x[34];const bool enabled=x[35]!=0.;
 const int bits[4]={4,1,2,8};
 for(int i=0;i<4;i++){
  double phase=x[21+3*i],target=x[22+3*i],timer=x[23+3*i];
  const bool down=(mask&bits[i])!=0,before=(previous&bits[i])!=0;
  if(enabled){if(down&&!before){timer=0.;target=.5;}if(!down&&before)target=1.;if(!down)timer+=.016;}
  double goal=target<phase?target+1.:target;
  phase=phase*(1.-7.75*.01)+goal*(7.75*.01);while(phase>1.)phase-=1.;
  out[3*i]=phase;out[3*i+1]=target;out[3*i+2]=timer;
  double p=phase;if(p>1.)p=1.;if(p<0.)p=0.;
  const int lower=(int)floor(p*16.),upper=(int)ceil(p*16.);const double blend=fmod(p*16.,1.);
  const double *table=i<2?FRONT:BACK;
  for(int j=0;j<4;j++){
   double targetAngle=timer>1.?table[j]:table[lower*4+j]*(1.-blend)+table[upper*4+j]*blend;
   const int index=5+i*4+j;
   double angle=j==0?x[index]-x[i<2?1:0]:x[index]-x[index-1];
   double rate=(targetAngle-angle)*27.;if(i<2)rate*=.8;
   out[12+i*4+j]=rate;
  }
 }
 const double targetBody[4]={.05,.87,-.07,-1.79};
 for(int j=0;j<4;j++){const int a=j==3?4:j+1;out[28+j]=(targetBody[j]-(x[a]-x[j]))*27.;}
}
'''
    return CudaModule(source,torch.device('cuda',device_index))


class CudaControls:
    def __init__(self,device='cuda:0'):
        if not torch.cuda.is_available():raise RuntimeError('CUDA Horse controls require CUDA-enabled PyTorch')
        device=torch.device(device)
        self.device=torch.device('cuda',torch.cuda.current_device() if device.index is None else device.index)
        # Batch workers may be fresh Python threads. A real allocation/fill
        # establishes PyTorch's primary CUDA context on this calling thread;
        # an empty zero-element tensor does not reliably do so.
        with torch.cuda.device(self.device):
            self._context_anchor=torch.ones(1,device=self.device)
        tables=Path(__file__).with_name('assets')/'control_tables.json'
        self.kernel=module(self.device.index,tables.read_text(encoding='utf-8'))

    def __call__(self,inputs):
        inputs=torch.as_tensor(inputs,dtype=torch.float64,device=self.device).contiguous()
        output=torch.empty((len(inputs),32),dtype=torch.float64,device=self.device)
        self.kernel('clop_controls',len(inputs),inputs,output,len(inputs))
        return output
