// Original-engine geometry, force units and counterfactual reward audit.
'use strict';
const assert=require('assert/strict');
const E=require('../../games/qwop/html/runtimes/engine.cjs');
const reward=require('../../envs/qwop/html/reward.js');
const near=(a,b)=>assert(Math.abs(a-b)<1e-11,`${a} != ${b}`);
const product=f=>f.height*f.upright*f.control*f.move;
// Fixed expected tolerance values, including the margins and saturation.
near(reward.factors(1.3,1,1,100/45.530).height,1);
near(reward.factors(.975,1,1,0).height,.1);
near(reward.factors(1.2,1,1,0).height,.8041284798014150);
near(reward.factors(1.0,1,1,0).height,.14058176581356735);
for(const [u,value] of [[1,1],[.9,1],[0,1/1.9],[-1,0]])near(reward.factors(2,u,1,0).upright,value);
for(const [v,value] of [[-2,1/6],[0,1/6],[100/45.530,1],[20,1]])near(reward.factors(2,1,1,v).move,value);
const g=E.createGame(),c=reward.prepareRun(g);
near(c.floorTop,9.14275);near(c.totalMass,103.0775);
assert.equal(c.bodies.length,12);
assert.deepEqual(reward.motorNames,['leftShoulder','rightShoulder','leftHip','rightHip','leftKnee','rightKnee']);
assert.deepEqual(c.caps,[1000,1000,6000,6000,3000,3000]);
near(reward.run(g,{},true).height_m,1.4764552929095265);
near(reward.run(g,{},true).upright_alignment,.9494407485625135);
near(reward.run(g),1/6);
// Exercise actual engine fields, including stationary target motors and signs.
for(const sign of [-1,0,1,2]) {
  c.motors.forEach((j,i)=>{j.m_motorForce=sign*c.caps[i];j.setMotorSpeed(0);});
  near(reward.run(g,{},true).factors.control,sign===0?1:.8);
}
c.motors.forEach(j=>{j.m_motorForce=0;});
c.bodies.forEach((b,i)=>{b.m_linearVelocity.x=i;});
const expected=.12*c.masses.reduce((sum,m,i)=>sum+m*i,0)/c.totalMass;
near(reward.run(g,{},true).speed_mps,expected);
const d=reward.run(g,{},true);near(product(d.factors),d.reward);
c.motors.forEach((j,i)=>{j.m_motorForce=c.caps[i];});
near(reward.run(g,{run_control_margin_ratio:2},true).factors.control,.95);
for(const [angle,u] of [[-Math.PI/2,1],[0,0],[Math.PI/2,-1]]) {
  c.bodies[0].m_sweep.a=angle;
  near(reward.run(g,{},true).upright_alignment,u);
}
// No special final-frame refund or failure penalty, even after native endGame.
const fallen=E.createGame();fallen.ODown=true;
let terminalFrames=0;
while(!fallen.gameEnded&&terminalFrames<80){fallen.update(1/30);terminalFrames++;}
assert(fallen.gameEnded);
const finalReward=reward.run(fallen);
near(reward(0,0,true,false,-999,{mode:'run'},terminalFrames,false,fallen),finalReward);
near(reward(0,0,false,false,-999,{mode:'run'},terminalFrames,true,fallen),finalReward);
// Calling either reward has no effect on physical state or solver caches.
function trace(mode) {
  E.handle({op:'init',num_envs:3,limit:60,death_reward:-5,
    reward_options:{mode,horizon_frames:7500,potential_scale:1}});
  return Array.from({length:125},(_,t)=>E.handle({op:'step',actions:[4,0,(t*7)%16]}));
}
const old=trace('completion_time'),run=trace('run');
let falls=0,timeouts=0;
run.forEach((batch,t)=>batch.forEach((r,i)=>{
  const a=old[t][i];
  for(const key of ['obs','final_obs','frame','distance','velocity','score','terminated','truncated','success'])assert.deepEqual(r[key],a[key],key);
  assert(Number.isFinite(r.reward)&&r.reward>=0&&r.reward<=1);
  falls+=+r.terminated;timeouts+=+r.truncated;
}));
assert(falls>0&&timeouts>0);
console.log(JSON.stringify({floor_top_y:c.floorTop,body_mass:c.totalMass,motor_caps:c.caps,
  initial_head_height_m:1.4764552929095265,initial_reward:1/6,trace_frames:125*3,
  falls,timeouts,physics_unchanged:true}));
