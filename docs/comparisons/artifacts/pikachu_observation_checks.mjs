// Read-only diagnostics of the pinned upstream JS physics; never trains a model.
// Run from the repository root:
// node docs/comparisons/artifacts/pikachu_observation_checks.mjs
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {Simulator, observation} from '../../../games/pikachu_volleyball/simulator.mjs';

const manifest = JSON.parse(readFileSync(new URL('../../../games/pikachu_volleyball/assets/provenance.json', import.meta.url)));
for (const [name, file] of Object.entries(manifest.files)) {
  const actual = createHash('sha256').update(readFileSync(new URL(`../../../games/pikachu_volleyball/assets/upstream/${name}`, import.meta.url))).digest('hex');
  assert.equal(actual, file.sha256);
}
const make = () => {
  const sim = new Simulator(1, {max_rally_frames:1800});
  sim.reset([0], [12345], [0]);
  return sim;
};
function copyInto(sim, snap) {
  const row=sim.rows[0];
  Object.assign(row.physics.player1, structuredClone(snap.physics.player1));
  Object.assign(row.physics.player2, structuredClone(snap.physics.player2));
  Object.assign(row.physics.ball, structuredClone(snap.physics.ball));
  for (const key of ['rng','previous','frames','ended']) row[key]=structuredClone(snap[key]);
}
function control20(row, side=0) {
  const g=row.physics, players=[g.player1,g.player2];
  const player=p=>[p.x,p.y,p.yVelocity,p.state,
    p.state===3?p.divingDirection:0,
    p.state===4?p.lyingDownDurationLeft:0,
    p.state===2?Math.max(0,p.delayBeforeNextFrame)+5-p.frameNumber:0,
    +row.previous[players.indexOf(p)]];
  return [...player(players[side]),...player(players[1-side]),g.ball.x,g.ball.y,g.ball.xVelocity,g.ball.yVelocity];
}
function kept30(row) {
  return observation(row,0).filter((_,i)=>![28,29,30,31,34].includes(i));
}
function quiet(sim) {
  const g=sim.rows[0].physics;
  Object.assign(g.ball,{x:100,y:100,xVelocity:0,yVelocity:0});
}

const report={engine_commit:manifest.commit,
  method:'Pinned original JS engine. Paired state injections diagnose dependencies; random trajectories start from normal reset. No training or exhaustive reachability proof.'};

// Inertial velocity is not stored: release immediately stops normal movement.
{
  const sim=make();quiet(sim);
  const x0=sim.rows[0].physics.player1.x;
  sim.step([[3,0]]);const x1=sim.rows[0].physics.player1.x;
  sim.step([[0,0]]);const x2=sim.rows[0].physics.player1.x;
  assert.deepEqual([x1-x0,x2-x1],[6,0]);
  report.player_release_displacement=[x1-x0,x2-x1];
}

// Ball vx is not recoverable from the observed position history after a hit.
{
  const a=make(),b=make();
  for(const sim of [a,b]) {
    Object.assign(sim.rows[0].physics.player1,{x:184,y:180,yVelocity:0,state:2,frameNumber:1,delayBeforeNextFrame:0});
    Object.assign(sim.rows[0].physics.ball,{x:175,y:145,xVelocity:0,yVelocity:5});
  }
  // Right input is clamped at the player's right boundary, so it changes the
  // outgoing power hit but leaves the player's observed position unchanged.
  a.step([[0,0]]);b.step([[3,0]]);
  const oa=observation(a.rows[0],0),ob=observation(b.rows[0],0);
  assert.deepEqual(oa.filter((_,i)=>i!==32),ob.filter((_,i)=>i!==32));
  assert.deepEqual([oa[32],ob[32]],[10,20]);
  a.step([[0,0]]);b.step([[0,0]]);
  report.ball_vx_not_position_history={injected_start:true,
    same_post_hit_observation_except_vx:true,post_hit_vx:[10,20],
    next_ball_x:[a.rows[0].physics.ball.x,b.rows[0].physics.ball.x]};
}

// Identical 35 observations but different normal-animation next observations.
{
  const a=make(),b=make();quiet(a);quiet(b);
  for (const sim of [a,b]) Object.assign(sim.rows[0].physics.player1,{frameNumber:2,delayBeforeNextFrame:3});
  a.rows[0].physics.player1.normalStatusArmSwingDirection=1;
  b.rows[0].physics.player1.normalStatusArmSwingDirection=-1;
  assert.deepEqual(observation(a.rows[0],0),observation(b.rows[0],0));
  a.step([[0,0]]);b.step([[0,0]]);
  assert.notDeepEqual(observation(a.rows[0],0),observation(b.rows[0],0));
  assert.deepEqual(control20(a.rows[0]),control20(b.rows[0]));
  report.hidden_animation_direction={injected:true,same_before_35:true,next_frames:[a.rows[0].physics.player1.frameNumber,b.rows[0].physics.player1.frameNumber],same_next_control20:true};
}

// Power-hit animation clock affects actual player state, not only graphics.
{
  const a=make(),b=make();quiet(a);quiet(b);
  for(const sim of [a,b]) Object.assign(sim.rows[0].physics.player1,{y:150,yVelocity:0,state:2,delayBeforeNextFrame:0});
  a.rows[0].physics.player1.frameNumber=4;b.rows[0].physics.player1.frameNumber=3;
  a.step([[0,0]]);b.step([[0,0]]);
  assert.deepEqual([a.rows[0].physics.player1.state,b.rows[0].physics.player1.state],[1,2]);
  report.power_clock_matters={injected:true,next_states:[1,2]};
}

// Time limit cannot be inferred from the 35 physical observations.
{
  const a=make(),b=make();quiet(a);quiet(b);b.rows[0].frames=1799;
  assert.deepEqual(observation(a.rows[0],0),observation(b.rows[0],0));
  const ea=a.step([[0,0]]).events[0],eb=b.step([[0,0]]).events[0];
  assert.deepEqual([ea.timeout,eb.timeout],[false,true]);
  report.hidden_elapsed_frames={injected:true,same_before_35:true,next_timeouts:[ea.timeout,eb.timeout]};
}

// Original AI boldness affects movement even when all 35 inputs agree.
{
  const a=make(),b=make();quiet(a);quiet(b);
  for(const sim of [a,b]) sim.rows[0].physics.ball.x=36;
  a.rows[0].physics.player1.computerBoldness=0;
  b.rows[0].physics.player1.computerBoldness=4;
  assert.deepEqual(observation(a.rows[0],0),observation(b.rows[0],0));
  a.step([[-1,0]]);b.step([[-1,0]]);
  const ys=[a.rows[0].physics.player1.y,b.rows[0].physics.player1.y];
  assert.notEqual(ys[0],ys[1]);
  report.hidden_builtin_ai_boldness={injected:true,same_before_35:true,next_player_y:ys};
}

// x->432-x is not a symmetry of the asymmetric ball wall rule.
{
  const a=make(),b=make();quiet(a);quiet(b);
  Object.assign(a.rows[0].physics.ball,{x:30,y:100,xVelocity:-15,yVelocity:0,previousX:45,previousY:100,previousPreviousX:60,previousPreviousY:100});
  Object.assign(b.rows[0].physics.ball,{x:402,y:100,xVelocity:15,yVelocity:0,previousX:387,previousY:100,previousPreviousX:372,previousPreviousY:100});
  const mirrored=raw=>raw.map((v,i)=>[0,13,26,28,30].includes(i)?432-v:[3,16,32].includes(i)?-v:v);
  const beforeLeft=observation(a.rows[0],0),beforeRight=mirrored(observation(b.rows[0],1));
  // Normalize signed zero for strict comparison.
  assert.deepEqual(beforeLeft.map(x=>x||0),beforeRight.map(x=>x||0));
  a.step([[0,0]]);b.step([[0,0]]);
  const xs=[a.rows[0].physics.ball.x,432-b.rows[0].physics.ball.x];
  assert.deepEqual(xs,[45,15]);
  report.mirroring_without_side={injected:true,same_canonical_before_35:true,next_canonical_ball_x:xs};
}

// Sampled natural trajectories: perturb only trail coordinates / power-hit flag.
// Also perturb the decorative arm direction to compare the proposed control state.
{
  const base=make(),variant=make();let randomState=123456789;
  const random=()=>{randomState^=randomState<<13;randomState^=randomState>>>17;randomState^=randomState<<5;return randomState>>>0;};
  let latchChecks=0,overlapChecks=0,transitions=0,powerClockChecks=0;
  for(let i=0;i<20000;i++) {
    if(base.rows[0].ended)base.reset([0],[random()||1],[random()%2]);
    const row=base.rows[0],g=row.physics;
    for(const p of [g.player1,g.player2]) {
      const overlap=Math.abs(g.ball.x-p.x)<=32&&Math.abs(g.ball.y-p.y)<=32;
      assert.equal(p.isCollisionWithBallHappened,overlap);
      latchChecks++;overlapChecks+=+overlap;
      if(p.state===2) {
        const r=Math.max(0,p.delayBeforeNextFrame)+5-p.frameNumber;
        assert.ok(r>=1&&r<=9);
        powerClockChecks++;
      }
    }
    const snap=structuredClone(row);
    copyInto(variant,snap);
    Object.assign(variant.rows[0].physics.ball,{previousX:-100,previousY:999,previousPreviousX:700,previousPreviousY:-200,isPowerHit:!g.ball.isPowerHit});
    const actions=[[random()%18,random()%18]];
    const e1=base.step(actions).events[0],e2=variant.step(actions).events[0];
    assert.deepEqual(kept30(base.rows[0]),kept30(variant.rows[0]));
    assert.deepEqual(e1,e2);
    copyInto(variant,snap);
    for(const p of [variant.rows[0].physics.player1,variant.rows[0].physics.player2]) {
      p.normalStatusArmSwingDirection=-p.normalStatusArmSwingDirection;
      if(p.state!==2){p.frameNumber=4-p.frameNumber;p.delayBeforeNextFrame=0;}
      if(p.state!==3)p.divingDirection=-p.divingDirection;
      if(p.state!==4)p.lyingDownDurationLeft=99;
    }
    const e3=variant.step(actions).events[0];
    assert.deepEqual(control20(base.rows[0]),control20(variant.rows[0]));
    assert.deepEqual(e1,e3);
    transitions++;
  }
  report.natural_trajectory_checks={transitions,latchChecks,overlapChecks,powerClockChecks,
    dropped_trail_and_ball_flag_same_retained30_and_event:true,
    perturbed_inactive_animation_and_modes_same_control20_and_event:true,
    scope:'20,000 sampled one-step paired transitions with both actions supplied externally. Finite validation only; not an exhaustive proof or a frozen-opponent equivalence test.'};
}
console.log(JSON.stringify(report,null,2));
