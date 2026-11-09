// Detector/scoring tests on the production C++ implementation.
#include "../games/dadnme/native/env.h"
#include <assert.h>
#include <stdio.h>
static void init(Env *e){memset(e,0,sizeof(*e));e->combo.enabled=true;e->combo.pending=-1;e->combo.budget=3;e->combo.decay=.5;}
static void sequence(Env *e,const char *s,bool hit){
  for(;*s;s++){comboToken(e,*s-'0');if(hit)comboHit(e);}
}
static void init3(Env *e){init(e);e->combo.version=3;e->combo.scale=.0025;e->combo.window=400;
  for(int i=0;i<COMBO_K;i++)e->combo.lastUse[i]=-1;}
static void init4(Env *e){init3(e);e->combo.version=4;e->combo.bonus=.5;e->combo.decay=.75;e->combo.cap=3;e->combo.minDamage=10;}
static void init5(Env *e){init3(e);e->combo.version=5;e->combo.bonus=1;e->combo.rotation=9;e->combo.minDamage=10;
  for(int i=0;i<COMBO_K;i++)e->combo.lastChain[i]=-1;e->combo.lastOpening[0]=e->combo.lastOpening[1]=-1;}
// One hit chain: the detector sees the pattern, the attributed damage, then the reset.
static void chain(Env *e,const char *s,double damage){sequence(e,s,true);e->combo.chainDamage=damage;comboFlush(e);}
int main(){
  Env e;
  const char *patterns[10]={"112","121","1111222","1112","11122","1112121","67","3","4","5"};
  const int kinds[10]={0,1,2,3,3,4,5,6,7,8};
  for(int i=0;i<10;i++){
    init(&e);sequence(&e,patterns[i],true);assert(e.combo.pending==kinds[i]);
    comboHit(&e);comboHit(&e);comboFlush(&e);
    assert(e.combo.counts[kinds[i]]==1&&e.combo.completions==1);
    assert(fabs(e.combo.paid-3.0/9*.5)<1e-12);
  }
  init(&e);sequence(&e,"1112121",false);comboFlush(&e);assert(e.combo.completions==0);
  init(&e);sequence(&e,"67",true);
  for(int i=0;i<100;i++){comboToken(&e,7);comboHit(&e);}
  comboFlush(&e);assert(e.combo.counts[5]==1);
  init(&e);sequence(&e,"1112121",true);comboFlush(&e);
  assert(e.combo.counts[3]==0&&e.combo.counts[4]==1); // no prefix double reward
  for(int i=0;i<100;i++){sequence(&e,"1112121",true);comboFlush(&e);}
  assert(e.combo.paid<=3.0/9+1e-12);
  puts("native combo detector: all patterns, alias, whiffs, duplicate victims, air spam, prefix and bound passed");

  // combo_v3: damage-weighted recency.
  const double scale=.0025;
  init3(&e);chain(&e,"67",100);assert(fabs(e.combo.paid-scale*100)<1e-12); // empty memory pays in full
  double before=e.combo.paid;chain(&e,"67",100);assert(e.combo.paid-before<1e-12);   // sole family pays nothing
  init3(&e);for(int i=0;i<200;i++)chain(&e,"67",50);double same=e.combo.paid;
  init3(&e);for(int i=0;i<200;i++)chain(&e,patterns[i%10],50);double rotated=e.combo.paid;
  // 10 patterns, 9 families: steady-state rotation pays most of each chain's damage.
  assert(same<scale*50+1e-12&&rotated>0.8*scale*50*200);
  init3(&e);for(int i=0;i<200;i++)chain(&e,i%2?"67":"4",50);double two=e.combo.paid;
  assert(two>same&&two<rotated);
  double total=0;for(int i=0;i<=COMBO_K;i++)total+=e.combo.memory[i];assert(total<=400+50);
  init3(&e);chain(&e,"1",80);assert(e.combo.paid==0&&e.combo.memory[COMBO_K]==80); // unrecognised damage: no bonus
  chain(&e,"67",80);assert(fabs(e.combo.paid-scale*80)<1e-12);
  init3(&e);sequence(&e,"67",false);e.combo.chainDamage=0;comboFlush(&e);assert(e.combo.paid==0);   // whiff
  printf("native combo v3: same %.4f, two families %.4f, rotation %.4f over 200 chains of 50 hp\n",same,two,rotated);

  // combo_v4: fixed bonus for the first chain of a family per checkpoint section.
  init4(&e);chain(&e,"67",50);assert(fabs(e.combo.paid-.5)<1e-12);
  chain(&e,"67",500);assert(fabs(e.combo.paid-.5)<1e-12);            // same family, same section: nothing, whatever the damage
  chain(&e,"112",9);assert(fabs(e.combo.paid-.5)<1e-12&&!e.combo.segUsed[0]); // below min damage: not credited
  chain(&e,"4",10);chain(&e,"112",10);assert(fabs(e.combo.paid-1.5)<1e-12);    // independent of damage
  chain(&e,"3",80);assert(fabs(e.combo.paid-1.5)<1e-12&&e.combo.segCredited==3); // section cap
  chain(&e,"1",80);assert(fabs(e.combo.paid-1.5)<1e-12);             // unrecognised
  sequence(&e,"5",false);e.combo.chainDamage=0;comboFlush(&e);assert(fabs(e.combo.paid-1.5)<1e-12); // whiff
  dadComboSection(&e,1);chain(&e,"67",50);assert(fabs(e.combo.paid-(1.5+.5*.75))<1e-12); // repeated family decays
  chain(&e,"3",50);assert(fabs(e.combo.paid-2.375)<1e-12);           // fresh family in the new section: full bonus
  dadComboSection(&e,0);chain(&e,"5",50);chain(&e,"4",50);assert(fabs(e.combo.paid-2.875)<1e-12); // no regress
  double mem=0;for(int i=0;i<=COMBO_K;i++)mem+=e.combo.memory[i];assert(mem>0);  // damage memory kept for the observation
  float obs[COMBO4_FEATURES];dadCombo4Observation(&e,obs);assert(!e.error);
  assert(obs[COMBO3_FEATURES+5]==1&&obs[COMBO3_FEATURES+6]==1&&obs[COMBO3_FEATURES+8]==1&&obs[COMBO3_FEATURES+7]==0);
  assert(obs[COMBO3_FEATURES+COMBO_K]==1&&fabs(obs[COMBO3_FEATURES+COMBO_K+1+5]-.5625)<1e-6);
  // Upper bound: every section credits at most cap families at full bonus.
  init4(&e);for(int sec=0;sec<11;sec++){dadComboSection(&e,sec);for(int i=0;i<10;i++)chain(&e,patterns[(i+sec)%10],50);}
  assert(e.combo.paid<=11*3*.5+1e-12);
  printf("native combo v4: rotating all families over 11 sections pays %.4f (bound %.1f)\n",e.combo.paid,11*3*.5);
  // combo_v5: rotation reward, credited per qualifying chain by the gap since that family's previous chain.
  const char *one[COMBO_K]={"112","121","1111222","1112","1112121","67","3","4","5"};
  init5(&e);chain(&e,"67",50);assert(fabs(e.combo.paid-1)<1e-12);                 // first chain of a family: full bonus
  chain(&e,"67",50);assert(fabs(e.combo.paid-(1+1./9))<1e-12);                   // immediate repeat: bonus/rotation
  chain(&e,"3",5);assert(fabs(e.combo.paid-(1+1./9))<1e-12&&e.combo.chainIndex==2);  // below min damage: ignored
  chain(&e,"11",50);sequence(&e,"112",false);e.combo.chainDamage=0;comboFlush(&e);
  assert(fabs(e.combo.paid-(1+1./9))<1e-12&&e.combo.chainIndex==2);              // unrecognised chain and whiff
  chain(&e,"3",1000);assert(fabs(e.combo.paid-(2+1./9))<1e-12);                  // damage independent
  chain(&e,"67",50);assert(fabs(e.combo.paid-(2+3./9))<1e-12);                   // gap 2 since the last dash S air
  float obs5[COMBO5_FEATURES];dadCombo5Observation(&e,obs5);assert(!e.error);
  assert(fabs(obs5[COMBO3_FEATURES+5]-1./9)<1e-6&&fabs(obs5[COMBO3_FEATURES+6]-2./9)<1e-6&&obs5[COMBO3_FEATURES+0]==1);
  init5(&e);for(int i=0;i<180;i++)chain(&e,"67",50);double single=e.combo.paid;
  assert(fabs(single-(1+179./9))<1e-9);
  init5(&e);for(int i=0;i<180;i++)chain(&e,one[5+i%2],50);double pair=e.combo.paid;
  assert(fabs(pair-(2+178*2./9))<1e-9);
  init5(&e);for(int i=0;i<180;i++)chain(&e,one[i%COMBO_K],50);double all=e.combo.paid;
  assert(fabs(all-180)<1e-9&&e.combo.chainIndex==180);                          // full rotation: bonus every chain
  for(int k=0;k<COMBO_K;k++)assert(e.combo.counts[k]==20);
  printf("native combo v5 over 180 chains: one family %.4f, two %.4f, all nine %.4f (bound 180)\n",single,pair,all);
  // Optional length weight max(1, w * matched pattern length): a long combo is worth its parts.
  init5(&e);e.combo.lengthWeight=.5;chain(&e,"1112121",50);assert(fabs(e.combo.paid-3.5)<1e-12);
  chain(&e,"3",50);assert(fabs(e.combo.paid-4.5)<1e-12);                      // one-token families keep weight 1
  chain(&e,"11122",50);assert(fabs(e.combo.paid-7)<1e-12);                    // aaas alias: matched length 5
  chain(&e,"112",50);assert(fabs(e.combo.paid-8.5)<1e-12);
  init5(&e);e.combo.lengthWeight=.5;chain(&e,"1112",50);chain(&e,"121",50);
  assert(fabs(e.combo.paid-3.5)<1e-12);                                         // split parts: 2 + 1.5, same as the loop
  printf("native combo v5 length weight 0.5: knife loop 3.5 = aaas 2 + asa 1.5\n");
  // Boss phase multiplier: chains while a boss is alive are scaled (0: unpaid) but still advance the rotation.
  init5(&e);e.combo.bossScale=0;e.combo.bossActive=true;chain(&e,"67",50);assert(e.combo.paid==0&&e.combo.chainIndex==1);
  e.combo.bossActive=false;chain(&e,"3",50);assert(fabs(e.combo.paid-1)<1e-12);
  printf("native combo v5 boss scale 0: boss-phase chains unpaid\n");
  // Partial credit for 7-input openings (prefixBonus 1, bonus 1): AAAA S lands, the chain ends without the juggle.
  init5(&e);e.combo.prefixBonus=1;chain(&e,"11112",50);                         // aaas suffix 1112 + juggle opening
  assert(fabs(e.combo.paid-2)<1e-12&&e.combo.lastChain[2]<0);                   // aaas 1 + opening 1; juggle stays fresh
  chain(&e,"111112",50);assert(fabs(e.combo.paid-(2+1./9))<1e-12);             // five As restart the string: no opening
  chain(&e,"11121",50);assert(fabs(e.combo.paid-(3+2./9))<1e-12);              // aaas again (gap 1) + fresh knife-loop opening
  printf("native combo v5 prefix: juggle/knife-loop openings earn partial credit, paid %.4f\n",e.combo.paid);
  // A repeated opening decays like a repeated family: aaas+A twice in a row pays the opening 1/9 the second time.
  init5(&e);e.combo.prefixBonus=1;chain(&e,"11121",50);assert(fabs(e.combo.paid-2)<1e-12);
  chain(&e,"11121",50);assert(fabs(e.combo.paid-(2+2./9))<1e-12);
  printf("native combo v5 prefix: a repeated opening decays (%.4f)\n",e.combo.paid);
  // Ladder: AAASA (1x), AAASAS (2x), finished knife loop keeps its opening credit.
  init5(&e);e.combo.prefixBonus=1;e.combo.prefixLadder=1;chain(&e,"11121",50);assert(fabs(e.combo.paid-2)<1e-12);
  chain(&e,"111212",50);assert(fabs(e.combo.paid-(2+3./9))<1e-12);             // aaas gap 1 + depth-6 opening gap 1 (x2)
  chain(&e,"1112121",50);assert(fabs(e.combo.paid-(3+5./9))<1e-12);            // fresh knife loop + depth-6 opening gap 1
  init5(&e);e.combo.prefixBonus=1;e.combo.prefixLadder=1;chain(&e,"1111222",50);
  assert(fabs(e.combo.paid-3)<1e-12&&e.combo.counts[2]==1);                    // fresh juggle 1 + fresh depth-6 opening 2
  printf("native combo v5 prefix ladder: deeper openings and finished combos pay more (%.4f)\n",e.combo.paid);
  // Juggle start: AAAA (no family) opens at half credit; AAAA S at full; the old ladder values are unchanged above.
  init5(&e);e.combo.prefixBonus=1;e.combo.prefixLadder=1;e.combo.juggleStart=1;chain(&e,"1111",50);
  assert(fabs(e.combo.paid-.5)<1e-12&&e.combo.chainIndex==0);
  chain(&e,"11112",50);assert(fabs(e.combo.paid-1.5)<1e-12);                  // aaas fresh 1; opening gap 0 since AAAA
  printf("native combo v5 juggle start: AAAA opens at half credit (%.4f)\n",e.combo.paid);
}
