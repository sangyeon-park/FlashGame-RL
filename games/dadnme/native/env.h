// MDP layer (observation/reward/actions) over the engine; see env_core.cjs.
#pragma once
#include "player.h"

enum { DAD_OBS = 256, DAD_STATS = 12 };
// Dynamic strings are interned for the lifetime of one episode (including instance names).
// Sustained attacks exceed 16k strings before the 20k-decision time limit.
HD Caps dadCaps() { Caps c={8192,32768,65536,4096,4096,4096,65536,1<<17,1<<22,1<<18,4096,4096,16384}; return c; }
struct DadEnemy { i32 uid; double health; bool alive; };
// horseRiders: remaining punches on reachable spring horses that still hide a kid (horse option only).
struct DadMeasure { double checkpoint, health, scroll, horseRiders; i32 root, count; bool alive; DadEnemy enemy[64]; };
struct DadState {
  i32 maxSteps, repeat, steps, frames, kills; u32 seed;
  bool done, success; double episodeReturn, maxScroll;
  // Optional: show a kid-carrying spring horse as an enemy and reward punching it.
  bool horse; i32 riderName;
  DadMeasure snapshot;
};
enum { DAD_HORSE_RIDERS = 3 };
const double DAD_HORSE_HIT_HP = 20;  // Each horse punch is rewarded like 20 hp of enemy damage.
HD double dadMax(double a, double b) { return a > b ? a : b; }
HD double dadMin(double a, double b) { return a < b ? a : b; }
HD double dadNum(Env *e, i32 o, i32 name) {
  if (o < 0) return 0;
  V v = getProp(e, o, name); return isNum(v) && isFinite(numOf(v)) ? numOf(v) : 0;
}
HD bool dadFlag(Env *e, i32 o, i32 name) { return o >= 0 && getProp(e, o, name) == V_TRUE; }
HD i32 dadObj(Env *e, i32 o, i32 name) { return o < 0 ? -1 : asObject(e, getProp(e, o, name)); }
HD i32 dadChild(Env *e, i32 p, i32 name) {
  i32 c = p < 0 ? -1 : childByName(e, p, lowerOf(e, name));
  return c >= 0 && !D(e, c)->removed ? c : -1;
}
HD i32 dadGame(Env *e) { return dadChild(e, e->root, N_game); }
HD i32 dadDude(Env *e) { return dadChild(e, dadGame(e), N_dude1); }
HD i32 dadIndexed(Env *e, i32 prefix, i32 i) { return concatStr(e, prefix, numberToStr(e, i)); }
HD i32 dadEnemies(Env *e, i32 g, i32 *out) {
  if (g < 0) return 0;
  i32 n = (i32)dadMin(64, dadMax(0, floor(dadNum(e, D(e,g)->obj, N_total_kids)))), count = 0;
  for (i32 i = 1; i <= n; i++) {
    i32 c = dadChild(e, g, dadIndexed(e, N_kid, i));
    if (c >= 0 && D(e,c)->obj >= 0) out[count++] = c;
  }
  return count;
}
HD void dadKeys(Env *e, i32 mask) {
  const i32 codes[6] = {65,83,37,38,39,40};
  for (i32 i=0;i<8;i++) e->keys[i]=0;
  for (i32 b=0;b<6;b++) if (mask & (1<<b)) e->keys[codes[b]>>5] |= 1u<<(codes[b]&31);
}
HD i32 dadMask(i32 action) { const i32 dirs[9]={0,8,24,16,48,32,36,4,12}; return dirs[action/4] | (action%4); }
HD void dadFrame(Env *e, DadState *s, i32 mask) { dadKeys(e,mask); runFrame(e); s->frames++; }
// Constant-table lookup only: never interns, so it cannot perturb the episode's string table.
HD i32 dadConstName(Env *e, const char *s) {
  i32 n=0; while (s[n]) n++;
  const Prog *p=e->P; u32 h=fnv((const u8 *)s,n); i32 mask=p->hashSize-1;
  for (i32 i=h&mask;;i=(i+1)&mask) { i32 id=p->sec[S_STRHASH][i]; if (id<0) return -1;
    if (strLen(e,id)==n && bytesEq(strPtr(e,id),(const u8 *)s,n)) return lowerOf(e,id); }
}
// Spring horses (objectN with a numeric rider count) that still hide a kid; f_PunchHorse spawns it at 0.
// reachable: only horses inside the current scroll limits (observation); the reward counts all of them.
HD i32 dadHorses(Env *e, DadState *s, i32 go, bool reachable, i32 *out, double *riders) {
  if (!s->horse || s->riderName<0) return 0;
  double left=dadNum(e,dadObj(e,go,N_limit_topleft),N_x), right=dadNum(e,dadObj(e,go,N_limit_bottomright),N_x);
  i32 n=0, count=(i32)floor(dadNum(e,go,N_object_index));
  for (i32 i=1;i<=count && n<4;i++) { i32 ob=dadObj(e,go,dadIndexed(e,N_object,i)); if (ob<0) continue;
    i32 c=dobjOf(e,ob); if (c<0 || D(e,c)->removed || !dadFlag(e,ob,N_active)) continue;
    V v=getProp(e,ob,s->riderName); if (!isNum(v) || !(numOf(v)>0)) continue;
    double x=dadNum(e,ob,N_x); if (reachable && (x<left || x>right)) continue;
    out[n]=ob; riders[n++]=numOf(v); }
  return n;
}
HD void dadMeasure(Env *e, DadState *s, DadMeasure *m) {
  i32 g=dadGame(e), d=dadDude(e);
  m->checkpoint=m->health=m->scroll=m->horseRiders=0; m->count=0; m->alive=d>=0; m->root=D(e,e->root)->currentFrame;
  if (g<0) return;
  i32 go=D(e,g)->obj;
  m->checkpoint=dadNum(e,go,N_checkpoint); m->scroll=-dadNum(e,go,N_game_x);
  if (d>=0) { m->health=dadNum(e,D(e,d)->obj,N_health); m->alive=getProp(e,D(e,d)->obj,N_alive)!=V_FALSE && m->health>0; }
  i32 rows[64]; m->count=dadEnemies(e,g,rows);
  for (i32 i=0;i<m->count;i++) { i32 c=rows[i], o=D(e,c)->obj; m->enemy[i].uid=D(e,c)->uid;
    m->enemy[i].health=dadNum(e,o,N_health); m->enemy[i].alive=dadFlag(e,o,N_alive); }
  i32 hs[4]; double rs[4]; i32 nh=dadHorses(e,s,go,false,hs,rs);
  for (i32 i=0;i<nh;i++) m->horseRiders+=rs[i];
}
HD void dadReset(Env *e, DadState *s, const Prog *p, Caps c, u32 seed, i32 maxSteps, i32 repeat, bool horse=false) {
  s->maxSteps=maxSteps; s->repeat=repeat; s->steps=s->frames=s->kills=0; s->seed=seed?seed:1;
  s->done=s->success=false; s->episodeReturn=0;
  envInit(e,p,c,s->seed,0,0);
  s->horse=horse; s->riderName=horse?dadConstName(e,"rider"):-1;
  if (horse && s->riderName<0) fail(e,34,0);
  for (i32 i=0;i<2000 && !e->error && dadDude(e)<0;i++) dadFrame(e,s,0);
  if (dadDude(e)<0) fail(e,30,s->frames);
  dadMeasure(e,s,&s->snapshot); s->maxScroll=s->snapshot.scroll;
}
// combo_v4 credits families per checkpoint section; reaching a new checkpoint opens a fresh section.
HD void dadComboSection(Env *e, double checkpoint) {
  ComboState *c=&e->combo; if (c->version!=4 || checkpoint<=c->segment) return;
  c->segment=(i32)checkpoint; c->segCredited=0; for (i32 i=0;i<COMBO_K;i++) c->segUsed[i]=0;
}
// True while a boss (enemy name >= 100) is alive; read-only, same test as the observation's boss flag.
HD bool dadBossAlive(Env *e) {
  i32 g=dadGame(e); if (g<0) return false; i32 enemies[64],ne=dadEnemies(e,g,enemies);
  for (i32 i=0;i<ne;i++) { i32 eo=D(e,enemies[i])->obj; if (dadFlag(e,eo,N_alive) && dadNum(e,eo,N_name)>=100) return true; }
  return false;
}
HD double dadHealth(Env *e) {
  i32 d=dadDude(e); if (d<0) return 0; i32 o=D(e,d)->obj;
  return dadMax(0,dadNum(e,o,N_health)/dadMax(1,dadNum(e,o,N_health_max)));
}
HD double dadStep(Env *e, DadState *s, i32 action) {
  if (s->done || action<0 || action>=36) { fail(e,31,action); return 0; }
  if (e->combo.enabled && e->combo.version==5) e->combo.bossActive=dadBossAlive(e);
  double reward=0; bool ended=false;
  for (i32 r=0;r<s->repeat && !ended && !e->error;r++) {
    double oldComboPaid=e->combo.paid, hurtBefore=e->combo.bossHurt>0&&e->combo.bossActive?dadHealth(e):0;
    dadFrame(e,s,dadMask(action));
    if (e->combo.bossHurt>0&&e->combo.bossActive) reward-=e->combo.bossHurt*dadMax(0,hurtBefore-dadHealth(e));
    if(e->combo.enabled&&e->combo.length&&e->frameCount-e->combo.lastAttack>=90)comboFlush(e);
    DadMeasure now; dadMeasure(e,s,&now); DadMeasure *was=&s->snapshot; dadComboSection(e,now.checkpoint);
    reward+=dadMax(0,now.checkpoint-was->checkpoint);
    for (i32 i=0;i<now.count;i++) for (i32 j=0;j<was->count;j++) if (now.enemy[i].uid==was->enemy[j].uid) {
      if (was->enemy[j].alive) reward+=0.005*dadMax(0,was->enemy[j].health-now.enemy[i].health);
      if (was->enemy[j].alive && !now.enemy[i].alive) { reward+=0.25; s->kills++; } break;
    }
    if (now.scroll>s->maxScroll) { reward+=0.0005*(now.scroll-s->maxScroll); s->maxScroll=now.scroll; }
    reward+=0.005*DAD_HORSE_HIT_HP*dadMax(0,was->horseRiders-now.horseRiders);
    reward-=0.005*dadMax(0,was->health-now.health); s->snapshot=now;
    if (now.root==5) { s->success=true; ended=true; reward+=5+(e->combo.enabled?e->combo.clearBonus:0); }
    else if (!now.alive || now.root==6) { ended=true; reward-=1; }
    if(e->combo.enabled){if(ended)comboFlush(e);reward+=e->combo.paid-oldComboPaid;}
  }
  reward-=0.0005; s->steps++;
  if(e->combo.enabled&&s->steps>=s->maxSteps&&!ended){double paid=e->combo.paid;comboFlush(e);reward+=e->combo.paid-paid;}
  s->episodeReturn+=reward; s->done=ended || s->steps>=s->maxSteps;
  return reward;
}
HD bool dadTruncated(DadState *s) { return s->done && !s->success && s->snapshot.alive && s->snapshot.root!=6 && s->steps>=s->maxSteps; }
HD void dadStats(DadState *s, double reward, float *out) {
  out[0]=(float)reward; out[1]=s->done && !dadTruncated(s); out[2]=dadTruncated(s); out[3]=(float)s->steps;
  out[4]=(float)s->episodeReturn; out[5]=(float)(s->snapshot.checkpoint+(s->success?1:0));
  out[6]=(float)s->kills; out[7]=s->success; out[8]=(float)s->snapshot.checkpoint; out[9]=(float)s->kills;
  out[10]=(float)s->frames; out[11]=(float)s->snapshot.health;
}
HD void dadPut(float *o, i32 *k, double v) { o[(*k)++]=(float)(isFinite(v)?dadMax(-10,dadMin(10,v)):0); }
HD const i32 *dadLabel(Env *e, i32 clip) {
  DObj *d=D(e,clip); return e->P->sec[S_LABELFRAMES]+2*(spriteRow(e,d->sprite)[3]+d->currentFrame);
}
HD double dadFacing(Env *e, i32 c) { cacheScaleRotation(e,D(e,c)); return D(e,c)->scaleXPct>0?1:-1; }
struct DadRow { i32 c, index; double x,y,dist; bool alive; double riders; };  // riders>0: horse shown as an enemy
HD bool dadBefore(Env *e, DadRow a, DadRow b) {
  if (a.alive!=b.alive) return a.alive;
  if (a.dist!=b.dist) return a.dist<b.dist;
  return a.index<b.index;
}
HD void dadInsert(Env *e, DadRow *rows, i32 *count, i32 cap, DadRow r) {
  i32 j=*count; if (j>cap-1) j=cap-1;
  if (*count>=cap && !dadBefore(e,r,rows[j])) return;
  while (j>0 && dadBefore(e,r,rows[j-1])) { rows[j]=rows[j-1]; j--; }
  rows[j]=r; if (*count<cap) (*count)++;
}
HD void dadObservation(Env *e, DadState *s, float *out) {
  for (i32 i=0;i<DAD_OBS;i++) out[i]=0;
  i32 g=dadGame(e),d=dadDude(e); if (g<0 || d<0) return;
  i32 go=D(e,g)->obj, dobj=D(e,d)->obj, k=0;
  double gx=dadNum(e,go,N_game_x),gy=dadNum(e,go,N_game_y),x=dadNum(e,dobj,N_x),y=dadNum(e,dobj,N_y);
  i32 lbr=dadObj(e,go,N_limit_bottomright),ltl=dadObj(e,go,N_limit_topleft);
  double right=dadNum(e,lbr,N_x),left=dadNum(e,ltl,N_x),top=dadNum(e,ltl,N_y),bottom=lbr<0?1:dadNum(e,lbr,N_y);
#define PUT(v) dadPut(out,&k,(v))
#define NUM(o,n) dadNum(e,(o),N_##n)
  i32 enemies[64],ne=dadEnemies(e,g,enemies),alive=0; bool boss=false;
  DadRow rows[6]; i32 nr=0;
  for (i32 i=0;i<ne;i++) { i32 c=enemies[i],eo=D(e,c)->obj; DadRow r;
    r.c=c;r.index=D(e,c)->uid;r.x=NUM(eo,x);r.y=NUM(eo,y);r.dist=fabs(r.x-x)+2*fabs(r.y-y);r.alive=dadFlag(e,eo,N_alive);r.riders=0;
    if (r.alive) { alive++; if (NUM(eo,name)>=100) boss=true; } dadInsert(e,rows,&nr,6,r); }
  i32 horses[4]; double riders[4]; i32 nh=dadHorses(e,s,go,true,horses,riders);
  for (i32 i=0;i<nh;i++) { DadRow r; r.c=horses[i]; r.index=1000000+i; r.x=NUM(horses[i],x); r.y=NUM(horses[i],y);
    r.dist=fabs(r.x-x)+2*fabs(r.y-y); r.alive=true; r.riders=riders[i]; alive++; dadInsert(e,rows,&nr,6,r); }
  PUT(NUM(go,checkpoint)/10); PUT(dadMax(0,NUM(go,kills_goal)-NUM(go,kills))/6); PUT(NUM(go,combo_count)/10);
  PUT((right-x)/1000);PUT((x-left)/1000);PUT((right+gx-640)/640);
  i32 arrow=dadChild(e,e->root,N_go_arrow);PUT(arrow>=0 && D(e,arrow)->currentFrame>1?1:0);
  PUT(alive/6.0);PUT(boss?1:0);PUT((double)s->steps/s->maxSteps);
  PUT((x+gx)/640);PUT((y+gy)/480);PUT((y-top)/dadMax(1,bottom-top));PUT(dadFacing(e,d));
  PUT(NUM(dobj,health)/dadMax(1,NUM(dobj,health_max)));PUT(NUM(dobj,rage)/dadMax(1,NUM(dobj,rage_goal)));
  const i32 flags[7]={N_dashing,N_punching,N_punched,N_punched2,N_walking,N_onground,N_nohit};
  for (i32 i=0;i<7;i++) PUT(dadFlag(e,dobj,flags[i])?1:0);
  double group=NUM(dobj,punch_group);for(i32 i=0;i<=5;i++) PUT(group==i?1:0);
  PUT(NUM(dobj,punch_num)/22);PUT(dadObj(e,dobj,N_item)>=0?1:0);i32 grab=dadObj(e,dobj,N_grab_pointer);PUT(grab>=0?1:0);
  const i32 timers[4]={N_left_timer,N_right_timer,N_up_timer,N_down_timer};
  for(i32 i=0;i<4;i++) PUT(dadMax(-1,dadMin(1,dadNum(e,dobj,timers[i])/10)));
  PUT(NUM(dobj,dashing_timer)/30);
  const i32 *label=dadLabel(e,d);i32 cls=label[0]<0?-1:(e->P->sec[S_LABELCLASS][label[0]]&255);
  for(i32 i=0;i<38;i++) PUT(cls==i?1:0);PUT(label[0]<0?0:(D(e,d)->currentFrame-label[1])/30.0);
  for(i32 i=0;i<6;i++) {
    if(i>=nr){k+=27;continue;} DadRow r=rows[i];
    if(r.riders>0){  // Horse: an alive enemy whose health is the punches left; other enemy fields stay 0.
      PUT(1);PUT((r.x-x)/400);PUT((r.y-y)/200);PUT(r.dist/600);PUT(r.riders/DAD_HORSE_RIDERS);
      PUT(r.riders*DAD_HORSE_HIT_HP/200);PUT(1);PUT(1);k+=19;continue;}
    i32 eo=D(e,r.c)->obj; double name=NUM(eo,name);
    PUT(1);PUT((r.x-x)/400);PUT((r.y-y)/200);PUT(r.dist/600);PUT(NUM(eo,health)/dadMax(1,NUM(eo,health_max)));
    PUT(NUM(eo,health)/200);PUT(r.alive?1:0);PUT(dadFacing(e,r.c));
    const i32 ef[4]={N_nohit,N_falling,N_onground,N_atv};for(i32 j=0;j<4;j++) PUT(dadFlag(e,eo,ef[j])?1:0);
    PUT(grab>=0 && grab==eo?1:0);PUT(dadObj(e,eo,N_item)>=0?1:0);PUT(name==100?1:0);PUT(name==101?1:0);PUT(NUM(eo,kid_type)/5);
    const i32 *el=dadLabel(e,r.c);i32 gi=el[0]<0?-1:((e->P->sec[S_LABELCLASS][el[0]]>>8)&255);
    for(i32 j=0;j<10;j++) PUT(gi==j?1:0);
  }
  DadRow objects[3];i32 no=0,count=(i32)floor(NUM(go,object_index));
  for(i32 i=1;i<=count;i++) { i32 ob=dadObj(e,go,dadIndexed(e,N_object,i));if(ob<0)continue;
    i32 c=dobjOf(e,ob);if(c<0 || D(e,c)->removed || !dadFlag(e,ob,N_active))continue;
    DadRow r;r.c=ob;r.index=i;r.x=NUM(ob,x);r.y=NUM(ob,y);r.dist=fabs(r.x-x)+2*fabs(r.y-y);r.alive=false;r.riders=0;dadInsert(e,objects,&no,3,r);
  }
  for(i32 i=0;i<3;i++){if(i>=no){k+=6;continue;}DadRow r=objects[i];i32 owner=dadObj(e,r.c,N_owner);
    PUT(1);PUT((r.x-x)/400);PUT((r.y-y)/200);PUT(owner>=0 && owner==dobj?1:0);PUT(owner>=0 && owner!=dobj?1:0);PUT(NUM(r.c,object_type)/10);}
  if(k!=DAD_OBS)fail(e,32,k);
#undef PUT
#undef NUM
}

HD void dadComboObservation(Env *e,float *out){
  ComboState *c=&e->combo;i32 k=0,total=0,coverage=0;
  for(i32 i=0;i<COMBO_K;i++){total+=c->counts[i];if(c->counts[i])coverage++;out[k++]=(float)c->counts[i]/(1+c->counts[i]);}
  for(i32 i=0;i<COMBO_K;i++)out[k++]=total?(float)c->counts[i]/total:0;
  out[k++]=(float)total/(1+total);out[k++]=(float)coverage/COMBO_K;out[k++]=c->budget?(float)dadMax(0,1-c->paid/c->budget):0;
  for(i32 i=0;i<COMBO_HISTORY;i++)for(i32 t=1;t<=COMBO_ALPHABET;t++)out[k++]=i<c->length&&c->tokens[i]==t?1:0;
  for(i32 i=-1;i<COMBO_K;i++)out[k++]=c->pending==i?1:0;
  out[k++]=(float)dadMin(1,(e->frameCount-c->lastAttack)/90.0);
  if(k!=COMBO_FEATURES)fail(e,33,k);
}
HD void dadCombo3Observation(Env *e,float *out){
  ComboState *c=&e->combo;i32 k=0;double total=0;
  for(i32 i=0;i<COMBO_K;i++)out[k++]=(float)c->counts[i]/(1+c->counts[i]);
  for(i32 i=0;i<=COMBO_K;i++)total+=c->memory[i];
  for(i32 i=0;i<=COMBO_K;i++)out[k++]=total>0?(float)(c->memory[i]/total):0;
  for(i32 i=0;i<COMBO_K;i++)out[k++]=c->lastUse[i]<0?1:(float)dadMin(1,(e->frameCount-c->lastUse[i])/900.0);
  // Right-aligned: the most recent accepted attack is always the last slot.
  for(i32 i=0;i<COMBO_HISTORY;i++){i32 j=c->length-COMBO_HISTORY+i;
    for(i32 t=1;t<=COMBO_ALPHABET;t++)out[k++]=j>=0&&c->tokens[j]==t?1:0;}
  for(i32 i=-1;i<COMBO_K;i++)out[k++]=c->pending==i?1:0;
  out[k++]=(float)dadMin(1,(e->frameCount-c->lastAttack)/90.0);
  out[k++]=(float)dadMin(1,c->chainDamage/c->window);
  if(k!=COMBO3_FEATURES)fail(e,33,k);
}
// v3 features, then this section's credited families, the section's credits used, and each family's next bonus factor.
HD void dadCombo4Observation(Env *e,float *out){
  ComboState *c=&e->combo;dadCombo3Observation(e,out);i32 k=COMBO3_FEATURES;
  for(i32 i=0;i<COMBO_K;i++)out[k++]=c->segUsed[i]?1:0;
  out[k++]=c->cap>0?(float)c->segCredited/c->cap:1;
  for(i32 i=0;i<COMBO_K;i++)out[k++]=(float)pow(c->decay,c->credited[i]);
  if(k!=COMBO4_FEATURES)fail(e,33,k);
}
// v3 features, then each family's next-chain bonus factor min(gap, rotation) / rotation.
HD void dadCombo5Observation(Env *e,float *out){
  ComboState *c=&e->combo;dadCombo3Observation(e,out);i32 k=COMBO3_FEATURES;
  for(i32 i=0;i<COMBO_K;i++){i32 gap=c->lastChain[i]<0?c->rotation:c->chainIndex-c->lastChain[i];
    out[k++]=c->rotation>0?(float)dadMin(1,(double)gap/c->rotation):0;}
  if(k!=COMBO5_FEATURES)fail(e,33,k);
}
HD void dadComboFeatures(Env *e,float *out){
  if(e->combo.version==5)dadCombo5Observation(e,out);
  else if(e->combo.version==4)dadCombo4Observation(e,out);
  else if(e->combo.version==3)dadCombo3Observation(e,out);else dadComboObservation(e,out);
}
