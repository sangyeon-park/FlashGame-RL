// Audit native geometry and candidate features; never edits game state definitions.
'use strict';
const assert = require('assert/strict');
const E = require('../../games/qwop/html/runtimes/engine.cjs');
const PARTS = ['torso','head','leftArm','leftCalf','leftFoot','leftForearm','leftThigh',
  'rightArm','rightCalf','rightFoot','rightForearm','rightThigh','hurdleBase','hurdleTop'];
const JOINTS = ['neck','leftShoulder','leftElbow','leftHip','leftKnee','leftAnkle',
  'rightShoulder','rightElbow','rightHip','rightKnee','rightAnkle','hurdleJoint'];
const physics = sprite => sprite._components.get('physicsBody').body;
const rows = [];
let frames = 0, resets = 0;
function record(g) {
  const obs = E.observation(g, frames, 7500);
  rows.push(obs);
  for (const sprite of g.floorSprites) {
    const b = physics(sprite);
    assert.equal(b.getPosition().y, 10.74275);
    assert.equal(b.getAngle(), 0);
    assert.equal(b.m_type, 0); // Static body: contacts cannot rotate the floor.
    const f = b.m_fixtureList;
    assert.equal(f.m_friction, .2);
    assert.equal(f.m_restitution, 0);
    const vertices = f.m_shape.m_vertices;
    assert.equal(vertices[0].y, vertices[1].y);
    assert.equal(vertices[2].y, vertices[3].y);
    assert.equal(Math.max(...vertices.map(v => v.x))-Math.min(...vertices.map(v => v.x)), 32);
  }
  for(let i=0;i<PARTS.length;i++) {
    const angle = physics(g[PARTS[i]]).getAngle();
    assert.equal(obs[8*i+3], Math.sin(angle));
    assert.equal(obs[8*i+4], Math.cos(angle));
  }
}
// Force camera recycling boundaries, including negative and near-finish positions.
const cameraChecks=[];
for(const x of [-640,-1,0,639,640,1280,10000,19999,20000]) {
  const g=E.createGame();g.world_camera.get_pos().set_x(x);
  const actual=g.world_camera.get_pos().x;
  g.update(1/30);frames++;record(g);
  const positions=Array.from(g.floorSprites,sprite=>physics(sprite).getPosition().x);
  const expected=[0,1,2].map(i=>(Math.floor(actual/640)+i)*32);
  assert.deepEqual(positions,expected);
  cameraChecks.push({requested_camera_x:x,camera_x:actual,floor_x:positions});
}
// Original-start fixed masks and a deterministic mixed-action sequence.
for(let mask=0;mask<17;mask++) {
  let g=E.createGame();record(g);
  for(let t=0;t<160;t++) {
    if(g.gameEnded){g=E.createGame();resets++;}
    const action=mask<16?mask:(t*7+3)%16;
    g.QDown=!!(action&1);g.WDown=!!(action&2);g.ODown=!!(action&4);g.PDown=!!(action&8);
    g.update(1/30);frames++;record(g);
  }
}
const constantIndices=Array.from({length:288},(_,i)=>i).filter(i=>rows.every(row=>row[i]===rows[0][i]));
const constValue=i=>{assert(constantIndices.includes(i),`Feature ${i} changed`);return rows[0][i];};
const values=i=>Array.from(new Set(rows.map(row=>row[i]))).sort((a,b)=>a-b);
const joints=JOINTS.map((name,i)=>{
  const j=E.createGame()[name],start=112+11*i;
  return {name,body_a:j.m_bodyA.getUserData(),body_b:j.m_bodyB.getUserData(),
    reference_angle:j.m_referenceAngle,motor_enabled:values(start+5),limit_enabled:values(start+6),
    lower_angle:j.m_lowerAngle,upper_angle:j.m_upperAngle,
    fixed_limits:name!=='leftHip'&&name!=='rightHip',
    motor_torque_always_zero:constantIndices.includes(start+9)&&rows[0][start+9]===0};
});
for(let i=0;i<JOINTS.length;i++)if(joints[i].fixed_limits){constValue(112+11*i+3);constValue(112+11*i+4);}
constValue(284);constValue(270);constValue(271);
const report={frames,original_start_resets:resets,samples:rows.length,flat_floor:true,
  floor:{count:3,static:true,y:10.74275,angle:0,width:32,friction:.2,restitution:0},
  camera_checks:cameraChecks,joints,started:constValue(284),
  hurdle_self_contact:[constValue(270),constValue(271)],
  qualification:'Source plus bounded original-engine traces; constant observations alone do not prove all reachable states or Markov sufficiency.'};
console.log(JSON.stringify(report,null,2));
