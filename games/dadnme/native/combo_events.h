// Read-only AVM call instrumentation. No extra game calls or RNG consumption.
#pragma once
HD double comboNum(Env *e,i32 o,i32 n) {
  if(o<0)return 0;V v=getProp(e,o,n);return isNum(v)&&isFinite(numOf(v))?numOf(v):0;
}
HD i32 comboDude(Env *e) {
  i32 g=childByName(e,e->root,N_game);if(g<0)return -1;
  i32 d=childByName(e,g,N_dude1);return d<0||D(e,d)->removed?-1:D(e,d)->obj;
}
HD i32 comboClass(Env *e,i32 o) {
  i32 d=o<0?-1:dobjOf(e,o);if(d<0)return -1;
  const i32 *sp=spriteRow(e,D(e,d)->sprite);
  const i32 *lb=e->P->sec[S_LABELFRAMES]+2*(sp[3]+D(e,d)->currentFrame);
  return lb[0]<0?-1:(e->P->sec[S_LABELCLASS][lb[0]]&255);
}
// v5 opening credit for chain family k (-1: unrecognised chain) before the chain takes its rotation index.
HD void comboOpenings(ComboState *c,i32 k,double scale) {
  const i32 depth[2]={c->prefixJuggle,c->prefixKnife},fam[2]={2,4};
  for(i32 j=0;j<2;j++)if(depth[j]&&c->prefixBonus>0&&(c->prefixLadder||k!=fam[j])){
    i32 f=fam[j],last=c->lastChain[f]>c->lastOpening[j]?c->lastChain[f]:c->lastOpening[j];
    i32 g=last<0?c->rotation:c->chainIndex-last;double level=c->prefixLadder?(depth[j]==4?0.5:depth[j]-4):1;
    c->paid+=c->prefixBonus*c->bonus*scale*level*(g<c->rotation?g:c->rotation)/c->rotation;c->lastOpening[j]=c->chainIndex;}
}
HD void comboFlush(Env *e) {
  ComboState *c=&e->combo;
  if(c->version>=3){
    // Damage-weighted recency: a family's share of recent player damage scales its next chain's bonus down.
    double total=0;for(i32 i=0;i<=COMBO_K;i++)total+=c->memory[i];
    if(c->pending>=0){i32 k=c->pending;
      if(c->version==3)c->paid+=c->scale*c->chainDamage*(1-(total>0?c->memory[k]/total:0));
      else if(c->version==5){if(c->chainDamage>=c->minDamage){
        i32 gap=c->lastChain[k]<0?c->rotation:c->chainIndex-c->lastChain[k];
        double w=c->lengthWeight>0&&c->lengthWeight*c->pendingLength>1?c->lengthWeight*c->pendingLength:1;
        double scale=c->bossActive?c->bossScale:1;
        comboOpenings(c,k,scale);
        c->paid+=c->bonus*w*scale*(gap<c->rotation?gap:c->rotation)/c->rotation;c->lastChain[k]=c->chainIndex++;}}
      else if(!c->segUsed[k]&&c->segCredited<c->cap&&c->chainDamage>=c->minDamage){
        c->paid+=c->bonus*pow(c->decay,c->credited[k]);c->segUsed[k]=1;c->segCredited++;c->credited[k]++;
      }
      c->counts[k]++;c->completions++;c->lastUse[k]=e->frameCount;
    } else if(c->version==5&&c->juggleStart&&c->chainDamage>=c->minDamage)comboOpenings(c,-1,c->bossActive?c->bossScale:1);
    if(c->chainDamage>0){double keep=exp(-c->chainDamage/c->window);
      for(i32 i=0;i<=COMBO_K;i++)c->memory[i]*=keep;
      c->memory[c->pending>=0?c->pending:COMBO_K]+=c->chainDamage;
    }
  } else if(c->pending>=0){i32 k=c->pending;
    c->paid+=c->budget/COMBO_K*(1-c->decay)*pow(c->decay,c->counts[k]);
    c->counts[k]++;c->completions++;
  }
  c->damage+=c->chainDamage;c->pending=-1;c->pendingLength=0;c->length=0;c->chainDamage=0;c->prefixJuggle=c->prefixKnife=0;
}
HD void comboToken(Env *e,i32 token) {
  ComboState *c=&e->combo;
  if(c->length==COMBO_HISTORY){for(i32 i=1;i<COMBO_HISTORY;i++)c->tokens[i-1]=c->tokens[i];c->length--;}
  c->tokens[c->length++]=token;c->lastAttack=e->frameCount;c->accepted++;
}
HD bool comboSuffix(ComboState *c,const char *s,i32 n) {
  if(c->length<n)return false;
  for(i32 i=0;i<n;i++)if(c->tokens[c->length-n+i]!=s[i]-'0')return false;
  return true;
}
HD void comboHit(Env *e) {
  ComboState *c=&e->combo;c->attributedHits++;
  // Tokens: A=1,S=2,uppercut=3,stomp=4,dashA=5,dashS=6,airS=7.
  // Longest completed suffix wins within a continuous attack chain.
  const char *patterns[10]={"112","121","1111222","1112","11122","1112121","67","3","4","5"};
  const i32 lens[10]={3,3,7,4,5,7,2,1,1,1};
  const i32 family[10]={0,1,2,3,3,4,5,6,7,8};
  for(i32 i=0;i<10;i++)if(lens[i]>c->pendingLength&&comboSuffix(c,patterns[i],lens[i])){
    c->pending=family[i];c->pendingLength=lens[i];
  }
  // Openings of the 7-input families, not preceded by another A (AAAAA restarts the punch string).
  bool lead=c->length<6||c->tokens[c->length-6]!=1,lead6=c->length<7||c->tokens[c->length-7]!=1;
  if(comboSuffix(c,"11112",5)&&lead&&c->prefixJuggle<5)c->prefixJuggle=5;
  if(comboSuffix(c,"11121",5)&&lead&&c->prefixKnife<5)c->prefixKnife=5;
  if(c->prefixLadder&&comboSuffix(c,"111122",6)&&lead6)c->prefixJuggle=6;
  bool lead4=c->length<5||c->tokens[c->length-5]!=1;
  if(c->juggleStart&&comboSuffix(c,"1111",4)&&lead4&&c->prefixJuggle<4)c->prefixJuggle=4;
  if(c->prefixLadder&&comboSuffix(c,"111212",6)&&lead6)c->prefixKnife=6;
}
struct ComboCall { i32 name, target, oldContext, oldActor; bool wasPunching, wasA, wasS; double health; };
HD ComboCall comboBefore(Env *e,i32 fn,V *args,i32 nargs) {
  ComboCall h={};h.name=e->P->sec[S_FUNCS][e->objs[fn].a*8];
  h.target=nargs?asObject(e,args[0]):-1;h.oldContext=e->combo.context;h.oldActor=e->combo.actor;
  if(h.name==N_f_Punch&&h.target==comboDude(e)) {
    h.wasPunching=getProp(e,h.target,N_punching)==V_TRUE;
    h.wasA=getProp(e,h.target,N_punched)==V_TRUE;h.wasS=getProp(e,h.target,N_punched2)==V_TRUE;
  }
  if(h.name==N_f_PunchHit) {
    e->combo.context=h.target==comboDude(e);e->combo.actor=h.target;
  }
  if(h.name==N_f_Damage&&e->combo.context&&h.target>=0&&h.target!=e->combo.actor)
    h.health=comboNum(e,h.target,N_health);
  if(h.name==N_f_PunchReset&&h.target==comboDude(e))comboFlush(e);
  return h;
}
HD void comboAfter(Env *e,ComboCall h) {
  if(h.name==N_f_Punch&&h.target==comboDude(e)&&!h.wasPunching&&getProp(e,h.target,N_punching)==V_TRUE){
    bool a=!h.wasA&&getProp(e,h.target,N_punched)==V_TRUE;
    bool s=!h.wasS&&getProp(e,h.target,N_punched2)==V_TRUE;
    if(a||s){i32 cls=comboClass(e,h.target),token=0;
      if(cls>=3&&cls<=6)token=1;
      else if((cls>=7&&cls<=10)||(cls>=12&&cls<=14))token=2;
      else if(cls==11)token=1;
      else if(cls==15)token=3;else if(cls==16)token=4;
      else if(cls==17)token=5;else if(cls==18)token=6;else if(cls==19)token=7;
      if(token)comboToken(e,token);
    }
  }
  if(h.name==N_f_Damage&&e->combo.context&&h.target!=e->combo.actor&&h.health>0){
    double now=comboNum(e,h.target,N_health);
    if(now<h.health){e->combo.chainDamage+=h.health-(now>0?now:0);comboHit(e);}
  }
  if(h.name==N_f_PunchHit){e->combo.context=h.oldContext;e->combo.actor=h.oldActor;}
}
