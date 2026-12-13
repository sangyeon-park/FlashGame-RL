// EDIT HERE: run and legacy native rewards, shared by all runtimes.
// Shared reward calculation; game state, contacts and success rules are unchanged.
// === RUN TASK: edit the reward here; state.py controls policy observations. ===
// Native velocities use dt=.04, whereas the displayed clock advances at 30Hz.
const QWOP_RUN_BODIES = ['torso','head','leftArm','leftCalf','leftFoot','leftForearm',
  'leftThigh','rightArm','rightCalf','rightFoot','rightForearm','rightThigh'];
const QWOP_RUN_MOTORS = ['leftShoulder','rightShoulder','leftHip','rightHip','leftKnee','rightKnee'];
globalThis.qwopPrepareRun = function(g) {
  const physics = sprite => sprite._components.get('physicsBody').body;
  const bodies = QWOP_RUN_BODIES.map(name=>physics(g[name]));
  const masses = bodies.map(b=>b.getMass());
  const motors = QWOP_RUN_MOTORS.map(name=>g[name]);
  const caps = motors.map(j=>j.m_maxMotorTorque);
  const floor = physics(g.floorSprites[0]);
  const floorTop = Math.min(...floor.m_fixtureList.m_shape.m_vertices.map(v=>floor.getWorldPoint(v).y));
  if(caps.some(c=>!Number.isFinite(c)||c<=0))throw Error('Invalid native motor torque cap');
  return g.runRewardCache={bodies,masses,motors,caps,floorTop,totalMass:masses.reduce((a,b)=>a+b,0)};
};
// Scalar definitions mirror dm_control tolerance: Gaussian .1 at margin,
// linear upright/move, quadratic control. No shaping or terminal settlement.
function qwopRunHeight(height,H) {
  const deficit=(Math.max(H-height,0)/H)*4;
  return Math.exp(-Math.LN10*deficit*deficit);
}
function qwopRunUpright(u) {return Math.max(0,Math.min((u+1)/1.9,1));}
function qwopRunControl(quality) {return .8+.2*quality;}
function qwopRunMove(speed,V,options={}) {
  const ratio=Math.max(0,Math.min(speed/V,1));
  // Experimental speed objective: weak standing signal, convex speed incentive.
  // Keep the historical operation order exact for all existing tasks/checkpoints.
  if(options.mode==='humanoid+speed') {
    const baseline=options.run_speed_baseline??.02;
    return baseline+(1-baseline)*ratio*ratio;
  }
  return (1+5*ratio)/6;
}
globalThis.qwopRunFactors = function(height,upright,controlQuality,speed,options={}) {
  const H=options.run_head_height??1.3,V=options.run_target_speed??(100/45.530);
  return {height:qwopRunHeight(height,H),upright:qwopRunUpright(upright),
    control:qwopRunControl(controlQuality),move:qwopRunMove(speed,V,options)};
};
globalThis.qwopRunReward = function(g,options={},diagnostics=false) {
  const c=g.runRewardCache||qwopPrepareRun(g);
  const height=(c.floorTop-c.bodies[1].getWorldCenter().y)/10;
  const upright=-Math.sin(c.bodies[0].getAngle());
  let momentum=0,quality=0;
  for(let i=0;i<12;i++)momentum+=c.masses[i]*c.bodies[i].getLinearVelocity().x;
  const speed=(.04*30/10)*momentum/c.totalMass;
  const margin=options.run_control_margin_ratio??1;
  for(let i=0;i<6;i++) {
    // m_motorForce is torque, not impulse. Do not divide by dt again.
    // Include the last solved torque even when endGame just disabled a motor.
    const e=c.motors[i].m_motorForce/(c.caps[i]*margin);
    quality+=Math.max(0,1-e*e);
  }
  const H=options.run_head_height??1.3,V=options.run_target_speed??(100/45.530);
  const reward=qwopRunHeight(height,H)*qwopRunUpright(upright)*qwopRunControl(quality/6)*qwopRunMove(speed,V,options);
  return diagnostics ? {reward,height_m:height,upright_alignment:upright,speed_mps:speed,
    factors:qwopRunFactors(height,upright,quality/6,speed,options)} : reward;
};

// === LEGACY TASKS: preserved for saved checkpoints. ===
globalThis.qwopFrameReward = function(previous,current,ended,success,deathReward,options={},frame=0,truncated=false,game=null) {
  if(['run','humanoid','humanoid+time','humanoid+speed'].includes(options.mode)) {
    const cost=options.mode==='humanoid+time' ? (options.humanoid_time_cost??.06) : 0;
    return qwopRunReward(game,options)-cost;
  }
  if(options.mode==='completion_time') {
    const horizon=options.horizon_frames;
    if(!Number.isInteger(horizon)||horizon<1||frame<1||frame>horizon)
      throw Error('Invalid finite-task horizon/frame');
    const terminal=ended||truncated;
    const phi=d=>(options.potential_scale ?? .1)*Math.max(0,Math.min(d/100,1));
    // All failures have total base return -1, regardless of failure time.
    const remainingCost=terminal ? (ended&&success ? 1 : -(horizon-frame)/horizon) : 0;
    return -1/horizon+remainingCost+(terminal ? 0 : phi(current))-phi(previous);
  }
  const cap=options.progress_cap ?? null;
  const start=cap===null ? previous : Math.min(previous,cap);
  const finish=cap===null ? current : Math.min(current,cap);
  return finish-start-(options.time_penalty ?? .01)+
    (ended ? (success ? (options.success_reward ?? 20) : deathReward) : 0);
};
if(typeof module!=='undefined') {
  module.exports=globalThis.qwopFrameReward;
  module.exports.prepareRun=globalThis.qwopPrepareRun;
  module.exports.run=globalThis.qwopRunReward;
  module.exports.factors=globalThis.qwopRunFactors;
  module.exports.bodyNames=QWOP_RUN_BODIES;
  module.exports.motorNames=QWOP_RUN_MOTORS;
}
