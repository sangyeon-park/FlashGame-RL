#include "env.h"
extern "C" __global__ void dad_sizes(long long *out) {
  out[0]=(long long)envLayout(dadCaps(),0,0);out[1]=sizeof(DadState);out[2]=sizeof(Prog);
}
extern "C" __global__ void dad_bind(Prog *p,const i32 *image) { progBind(p,image); }
extern "C" __global__ void dad_reset_cuda(u8 *arenas,u8 *states,const Prog *p,const u32 *seeds,
    i32 count,i32 bytes,i32 stateBytes,i32 maxSteps,i32 repeat,float *obs,i32 *errors) {
  i32 i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  Env *e=(Env *)(arenas+(u64)i*bytes);DadState *s=(DadState *)(states+(u64)i*stateBytes);
  dadReset(e,s,p,dadCaps(),seeds[i],maxSteps,repeat);dadObservation(e,s,obs+i*DAD_OBS);
  errors[2*i]=e->error;errors[2*i+1]=e->errorDetail;
}
extern "C" __global__ void dad_step_cuda(u8 *arenas,u8 *states,i32 count,i32 bytes,i32 stateBytes,
    const i32 *actions,const i32 *active,float *obs,float *stats,i32 *errors) {
  i32 i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  Env *e=(Env *)(arenas+(u64)i*bytes);DadState *s=(DadState *)(states+(u64)i*stateBytes);
  double reward=0;if(active[i] && !s->done)reward=dadStep(e,s,actions[i]);
  dadObservation(e,s,obs+i*DAD_OBS);dadStats(s,reward,stats+i*DAD_STATS);
  if(!active[i])stats[i*DAD_STATS+1]=stats[i*DAD_STATS+2]=0;
  errors[2*i]=e->error;errors[2*i+1]=e->errorDetail;
}
extern "C" __global__ void dad_tick_cuda(u8 *arenas,i32 count,i32 bytes,i32 *out) {
  i32 i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  Env *e=(Env *)(arenas+(u64)i*bytes);out[i]=(i32)dadNum(e,e->globals,N_rlTick);
}
