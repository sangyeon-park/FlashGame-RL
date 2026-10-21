// Research diagnostics only: no environment/model changes and no learning.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {Simulator} from '../../../games/pikachu_volleyball/simulator.mjs';
import {MatchBatch} from '../../../games/pikachu_volleyball/duckll_matches.mjs';

const print=console.log;console.log=()=>{};
const manifest=JSON.parse(readFileSync(new URL('../../../games/pikachu_volleyball/assets/provenance.json',import.meta.url)));
const duck=JSON.parse(readFileSync(new URL('../../../games/pikachu_volleyball/assets/duckll_provenance.json',import.meta.url)));
for(const [folder,record] of [['upstream',manifest],['duckll_upstream',duck]]) {
  for(const name of ['physics.js','rand.js']) {
    const hash=createHash('sha256').update(readFileSync(new URL(`../../../games/pikachu_volleyball/assets/${folder}/${name}`,import.meta.url))).digest('hex');
    assert.equal(hash,record.files[name].sha256);
  }
}
const mirrorAction=[0,1,2,4,3,5,7,6,9,8,10,12,11,13,15,14,17,16];
function compact(row,side=0,{identity=true,time=false,flag=false}={}) {
  const g=row.physics,players=[g.player1,g.player2];
  const encode=i=>{
    const p=players[i];
    return [p.x,p.y,p.yVelocity,p.state,p.state===3?p.divingDirection:0,
      p.state===4?p.lyingDownDurationLeft:0,
      p.state===2?Math.max(p.delayBeforeNextFrame,0)+5-p.frameNumber:0,+row.previous[i]];
  };
  const values=[...encode(side),...encode(1-side),g.ball.x,g.ball.y,g.ball.xVelocity,g.ball.yVelocity];
  if(side===1) {
    for(const i of [0,8,16])values[i]=432-values[i];
    for(const i of [4,12,18])values[i]=-values[i];
  }
  // Compare numeric states rather than the IEEE sign of zero.
  const result=values.map(v=>v||0);
  if(identity)result.push(side===0?-1:1);
  if(time)result.push(1800-row.frames);
  if(flag)result.push(+g.ball.isPowerHit);
  return result;
}
function copyInto(destination,source) {
  const g=destination.physics;
  for(const name of ['player1','player2']) {
    const serve=g[name].serve;
    Object.assign(g[name],structuredClone(source.physics[name]));
    if(serve) {
      Object.assign(serve,structuredClone(source.physics[name].serve));
      g[name].serve=serve;
    }
  }
  Object.assign(g.ball,structuredClone(source.physics.ball));
  for(const key of Object.keys(source))if(key!=='physics')destination[key]=structuredClone(source[key]);
}
function make() {
  const sim=new Simulator(1,{max_rally_frames:1800});
  sim.reset([0],[12345],[0]);return sim;
}
const report={engine_commit:manifest.commit,duckll_commit:duck.commit,
  scope:'Canonical compact-state review. Physical states use the original engine. Paired injected states and finite samples are not an exhaustive reachable-state or performance proof.'};

// The earlier 20 coordinates alias the two actual physical sides after mirroring.
{
  const left=make(),right=make();
  Object.assign(left.rows[0].physics.ball,{x:30,y:100,xVelocity:-15,yVelocity:0});
  Object.assign(right.rows[0].physics.ball,{x:402,y:100,xVelocity:15,yVelocity:0});
  assert.deepEqual(compact(left.rows[0],0,{identity:false}),compact(right.rows[0],1,{identity:false}));
  assert.notDeepEqual(compact(left.rows[0],0),compact(right.rows[0],1));
  left.step([[0,0]]);right.step([[0,0]]);
  report.side_required={same_canonical20:true,different_canonical21:true,
    next_canonical_ball_x:[compact(left.rows[0],0)[16],compact(right.rows[0],1)[16]]};
}
// Same canonical21 state, different time-limit outcome; a clock distinguishes it.
{
  const a=make(),b=make();b.rows[0].frames=1799;
  assert.deepEqual(compact(a.rows[0]),compact(b.rows[0]));
  assert.notDeepEqual(compact(a.rows[0],0,{time:true}),compact(b.rows[0],0,{time:true}));
  const ea=a.step([[0,0]]).events[0],eb=b.step([[0,0]]).events[0];
  assert.deepEqual([ea.timeout,eb.timeout],[false,true]);
  report.clock_required={same_canonical21:true,different_canonical22:true,timeouts:[ea.timeout,eb.timeout]};
}
// Check active power-clock aliases, both actual courts, every learner action,
// and both previous-key values. All external opponent actions here are NOOP.
{
  const sim=make(),groups=new Map();let cases=0,aliasComparisons=0;
  for(const side of [0,1])for(let action=0;action<18;action++)for(const previous of [false,true]) {
    for(let frame=0;frame<=4;frame++)for(let delay=0;delay<=4;delay++) {
      sim.reset([0],[12345],[0]);const row=sim.rows[0],g=row.physics;
      const player=side===0?g.player1:g.player2;
      Object.assign(player,{x:side===0?120:312,y:150,yVelocity:0,state:2,frameNumber:frame,delayBeforeNextFrame:delay});
      Object.assign(g.ball,{x:216,y:30,xVelocity:0,yVelocity:1});
      row.previous[side]=previous;
      const before=compact(row,side),clock=delay+5-frame;
      const actions=[0,0];actions[side]=side===0?action:mirrorAction[action];
      const event=sim.step([actions]).events[0],after=compact(row,side);
      const key=JSON.stringify([side,action,previous,clock]);
      const output={before,after,event};
      if(groups.has(key)){assert.deepEqual(output,groups.get(key));aliasComparisons++;}
      else groups.set(key,output);
      const expectedClock=clock===1?0:clock-1;
      assert.equal(after[6],expectedClock);
      cases++;
    }
  }
  report.power_clock={cases,alias_comparisons:aliasComparisons,unique_groups:groups.size,
    scope:'Injected f=0..4,d=0..4; includes combinations outside the usual reachable power animation. Same sum gives same next compact state in these cases.'};
}
// Natural reset trajectories: removed decorative values do not change the next
// canonical21 state for either player when both physical actions are supplied.
{
  const base=make(),variant=make();let randomState=987654321,transitions=0;
  const random=()=>{randomState^=randomState<<13;randomState^=randomState>>>17;randomState^=randomState<<5;return randomState>>>0;};
  for(let i=0;i<6000;i++) {
    if(base.rows[0].ended)base.reset([0],[random()||1],[random()%2]);
    copyInto(variant.rows[0],base.rows[0]);
    const row=variant.rows[0];
    Object.assign(row.physics.ball,{previousX:999,previousY:-999,previousPreviousX:-333,previousPreviousY:333,isPowerHit:!row.physics.ball.isPowerHit});
    for(const p of [row.physics.player1,row.physics.player2]) {
      p.normalStatusArmSwingDirection=-p.normalStatusArmSwingDirection;
      if(p.state!==2){p.frameNumber=4-p.frameNumber;p.delayBeforeNextFrame=0;}
      if(p.state!==3)p.divingDirection=-p.divingDirection;
      if(p.state!==4)p.lyingDownDurationLeft=99;
    }
    for(const side of [0,1])assert.deepEqual(compact(base.rows[0],side),compact(row,side));
    const canonical=[random()%18,random()%18],world=[canonical[0],mirrorAction[canonical[1]]];
    const ea=base.step([world]).events[0],eb=variant.step([world]).events[0];
    assert.deepEqual(ea,eb);
    for(const side of [0,1])assert.deepEqual(compact(base.rows[0],side),compact(variant.rows[0],side));
    transitions++;
  }
  report.canonical21_sampled_physics={transitions,player_transition_comparisons:2*transitions,
    canonical_actions_mapped_to_physical:true,retained_state_and_events_equal:true,
    scope:'External joint actions, original starts; not a frozen-36-input-opponent or DuckLL equivalence proof.'};
}
// DuckLL receives a counterfactual flip of only isPowerHit on snapshots of natural
// games. Preserve both RNG streams and ServeMachine prototypes in the comparison.
{
  let randomState=111333777;
  const random=()=>{randomState^=randomState<<13;randomState^=randomState>>>17;randomState^=randomState<<5;return randomState>>>0;};
  const examples=[];let comparisons=0,differences=0;
  for(const profile of ['L0','L1','L2']) {
    const a=new MatchBatch({profile,winning_score:15,max_rally_frames:1800});
    const b=new MatchBatch({profile,winning_score:15,max_rally_frames:1800});
    a.reset([12345],[0],[0]);b.reset([12345],[0],[0]);
    for(let i=0;i<3000;i++) {
      if(a.rows[0].done)a.reset([random()||1],[random()%2],[random()%2]);
      const source=a.rows[0];copyInto(b.rows[0],source);
      b.rows[0].physics.ball.isPowerHit=!source.physics.ball.isPowerHit;
      const before=compact(source,source.side,{time:true});
      assert.deepEqual(before,compact(b.rows[0],source.side,{time:true}));
      const flag=source.physics.ball.isPowerHit,action=random()%18;
      a.step([action]);b.step([action]);
      const afterA=compact(a.rows[0],source.side,{time:true}),afterB=compact(b.rows[0],source.side,{time:true});
      if(JSON.stringify(afterA)!==JSON.stringify(afterB)) {
        differences++;
        if(examples.length<3)examples.push({profile,frame:source.frames,side:source.side,
          injected_flip:true,before_flag:flag,same_before_canonical22:true,
          differences:afterA.map((v,j)=>v===afterB[j]?null:{index:j,baseline:v,flipped:afterB[j]}).filter(Boolean)});
      }
      comparisons++;
    }
  }
  report.duckll_flag_probe={comparisons,differences,examples,
    scope:'Baseline states from natural games; flipped flag is a counterfactual injected state, not a certified second reachable history.'};
}
console.log=print;
console.log(JSON.stringify(report,null,2));
