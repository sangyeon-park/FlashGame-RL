// Host build of the C++ engine: C ABI for Python (ctypes) and a trace-comparison driver.
//   g++ -O2 -ffp-contract=off -fno-fast-math -shared -o dadnme_native.dll host.cpp
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <io.h>
#include "env.h"

struct DadHandle { Prog prog; Caps caps; Env *env; DadState state; bool comboEnabled, horse; i32 comboVersion, comboCap, comboRotation; double comboBudget, comboDecay, comboScale, comboWindow, comboBonus, comboMinDamage, comboLengthWeight, comboClearBonus, comboBossScale, comboBossHurt, comboPrefixBonus; i32 comboPrefixLadder, comboJuggleStart; };

extern "C" {
__declspec(dllexport) u64 dad_env_bytes(const Caps *c) { return envLayout(*c, 0, 0); }
__declspec(dllexport) void dad_prog_bind(Prog *p, const i32 *image) { progBind(p, image); }
__declspec(dllexport) i32 dad_prog_size(void) { return (i32)sizeof(Prog); }
__declspec(dllexport) DadHandle *dad_create(const i32 *image) {
  DadHandle *h=(DadHandle *)calloc(1,sizeof(DadHandle)); if(!h)return 0;
  progBind(&h->prog,image);h->caps=dadCaps();h->env=(Env *)calloc(1,envLayout(h->caps,0,0));
  if(!h->env){free(h);return 0;}return h;
}
__declspec(dllexport) void dad_destroy(DadHandle *h) { if(h){free(h->env);free(h);} }
__declspec(dllexport) i32 dad_reset(DadHandle *h,u32 seed,i32 maxSteps,i32 repeat,float *out) {
  dadReset(h->env,&h->state,&h->prog,h->caps,seed,maxSteps,repeat,h->horse);
  ComboState *c=&h->env->combo;
  c->enabled=h->comboEnabled;c->version=h->comboVersion;c->budget=h->comboBudget;c->decay=h->comboDecay;
  c->scale=h->comboScale;c->window=h->comboWindow;c->pending=-1;for(i32 i=0;i<COMBO_K;i++)c->lastUse[i]=-1;
  c->bonus=h->comboBonus;c->minDamage=h->comboMinDamage;c->cap=h->comboCap;c->segment=(i32)h->state.snapshot.checkpoint;
  c->rotation=h->comboRotation;c->lengthWeight=h->comboLengthWeight;c->clearBonus=h->comboClearBonus;c->bossScale=h->comboBossScale;c->bossHurt=h->comboBossHurt;c->prefixBonus=h->comboPrefixBonus;c->prefixLadder=h->comboPrefixLadder;c->juggleStart=h->comboJuggleStart;c->lastOpening[0]=c->lastOpening[1]=-1;for(i32 i=0;i<COMBO_K;i++)c->lastChain[i]=-1;
  dadObservation(h->env,&h->state,out);if(h->comboEnabled)dadComboFeatures(h->env,out+DAD_OBS);return h->env->error;
}
__declspec(dllexport) i32 dad_step(DadHandle *h,i32 action,i32 active,float *obs,float *stats) {
  double reward=0;if(active && !h->state.done)reward=dadStep(h->env,&h->state,action);
  dadObservation(h->env,&h->state,obs);if(h->comboEnabled)dadComboFeatures(h->env,obs+DAD_OBS);dadStats(&h->state,reward,stats);if(!active)stats[1]=stats[2]=0;
  return h->env->error;
}
__declspec(dllexport) void dad_combo_config(DadHandle *h,double budget,double decay){h->comboEnabled=true;h->comboVersion=2;h->comboBudget=budget;h->comboDecay=decay;}
__declspec(dllexport) void dad_combo_v3_config(DadHandle *h,double scale,double window){h->comboEnabled=true;h->comboVersion=3;h->comboScale=scale;h->comboWindow=window;}
__declspec(dllexport) void dad_combo_v4_config(DadHandle *h,double bonus,double decay,i32 cap,double minDamage,double window){
  h->comboEnabled=true;h->comboVersion=4;h->comboBonus=bonus;h->comboDecay=decay;h->comboCap=cap;h->comboMinDamage=minDamage;h->comboWindow=window;}
__declspec(dllexport) void dad_combo_v5_config(DadHandle *h,double bonus,i32 rotation,double minDamage,double window,double lengthWeight,double clearBonus,double bossScale,double bossHurt,double prefixBonus,i32 prefixLadder,i32 juggleStart){
  h->comboEnabled=true;h->comboVersion=5;h->comboBonus=bonus;h->comboRotation=rotation;h->comboMinDamage=minDamage;h->comboWindow=window;
  h->comboLengthWeight=lengthWeight;h->comboClearBonus=clearBonus;h->comboBossScale=bossScale;h->comboBossHurt=bossHurt;h->comboPrefixBonus=prefixBonus;h->comboPrefixLadder=prefixLadder;h->comboJuggleStart=juggleStart;}
__declspec(dllexport) void dad_horse_config(DadHandle *h,i32 enabled){h->horse=enabled!=0;}
__declspec(dllexport) void dad_combo_stats(DadHandle *h,float *out){
  ComboState *c=&h->env->combo;out[0]=(float)c->paid;i32 coverage=0;for(i32 i=0;i<COMBO_K;i++){out[4+i]=(float)c->counts[i];if(c->counts[i])coverage++;}
  out[1]=(float)coverage/COMBO_K;out[2]=(float)c->attributedHits;out[3]=(float)c->accepted;out[4+COMBO_K]=(float)c->damage;
}
__declspec(dllexport) i32 dad_tick(DadHandle *h) { return (i32)dadNum(h->env,h->env->globals,N_rlTick); }
__declspec(dllexport) i32 dad_error_detail(DadHandle *h) { return h->env->errorDetail; }
__declspec(dllexport) u64 dad_bytes() { return envLayout(dadCaps(),0,0); }
__declspec(dllexport) void dad_usage(DadHandle *h,i32 *out) {
  Env *e=h->env;out[0]=e->liveObjs;out[1]=e->liveProps;out[2]=e->liveDobjs;
  out[3]=e->nDstr;out[4]=e->dstrUsed;out[5]=e->frameCount;
}
}

#ifdef DAD_TRACE_MAIN
static const int KEY_CODES[6] = {65, 83, 37, 38, 39, 40};
static void setKeys(Env *e, int mask) {
  for (int i = 0; i < 8; i++) e->keys[i] = 0;
  for (int b = 0; b < 6; b++) if (mask & (1 << b)) e->keys[KEY_CODES[b] >> 5] |= 1u << (KEY_CODES[b] & 31);
}
static void *readFile(const char *path, long *size) {
  FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(2); }
  fseek(f, 0, SEEK_END); *size = ftell(f); fseek(f, 0, SEEK_SET);
  void *b = malloc(*size + 1); fread(b, 1, *size, f); fclose(f); ((char *)b)[*size] = 0; return b;
}
int main(int argc, char **argv) {
  _setmode(_fileno(stdout), _O_BINARY);
  if (argc < 5) { fprintf(stderr, "usage: %s program.bin frames seed masks.json\n", argv[0]); return 2; }
  long n;
  const i32 *image = (const i32 *)readFile(argv[1], &n);
  int frames = atoi(argv[2]); u32 seed = (u32)strtoul(argv[3], 0, 10);
  char *mj = (char *)readFile(argv[4], &n);
  int *masks = (int *)calloc(n / 2 + 2, sizeof(int)); int nm = 0;
  for (char *p = mj; *p;) { if (*p >= '0' && *p <= '9') { masks[nm++] = (int)strtol(p, &p, 10); } else p++; }
  Prog prog; progBind(&prog, image);
  Caps c = {1 << 16, 1 << 17, 1 << 18, 1 << 15, 1 << 15, 1 << 13, 1 << 20, 1 << 21, 1 << 30, 1 << 22, 1 << 14, 1 << 14, 1 << 16};
  u64 bytes = envLayout(c, 0, 0);
  Env *e = (Env *)calloc(1, bytes);
  i32 traceCap = 1 << 24;
  char *trace = (char *)malloc(traceCap);
  envInit(e, &prog, c, seed, trace, traceCap);
  for (int t = 0; t < frames && !e->error; t++) {
    V started = getProp(e, e->globals, N_rlStarted);
    int mask = 0;
    if (started == V_TRUE) { int j = (int)numOf(getProp(e, e->globals, N_rlTick)) + 1; mask = j < nm ? masks[j] : 0; }
    else mask = nm ? masks[0] : 0;
    setKeys(e, mask);
    runFrame(e);
    if (e->traceLen > traceCap / 2) { fwrite(trace, 1, e->traceLen, stdout); e->traceLen = 0; }
  }
  fwrite(trace, 1, e->traceLen, stdout);
  if (e->error) { fprintf(stderr, "engine error %d detail %d at frame %d\n", e->error, e->errorDetail, e->frameCount); return 1; }
  fprintf(stderr, "frames %d objs %d props %d scopes %d refs %d dobjs %d strs %d bytes %d\n", e->frameCount, e->liveObjs,
          e->liveProps, e->liveScopes, e->liveRefs, e->liveDobjs, e->nDstr, e->dstrUsed);
  return 0;
}
#endif
