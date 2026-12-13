// Runtime tests of the original engine with the headless display services.
const assert = require('assert/strict');
const E = require('../games/qwop/html/runtimes/engine.cjs');
const start = E.observation(E.createGame(), 0, 7500);
assert.equal(start.length, 288);
const game = E.createGame();
// Regression: parsing JSON in the host realm misclassified arrays and swapped
// body geometry (e.g. left calf became a foot). Check actual native dimensions.
const calf=game.leftCalf._components.get('physicsBody').body;
assert.equal(calf.m_mass,7.5);
assert.equal(calf.m_fixtureList.m_shape.m_vertices[1].x,2.5);
assert.equal(game.leftFoot._components.get('physicsBody').body.m_mass,10.935000000000002);
let called;
const step = game.m_world.step.bind(game.m_world);
game.m_world.step = (...args) => {called=args; return step(...args);};
game.update(1/30);
assert.deepEqual(called, [.04,5,5]);

const trace = actions => {
  const g = E.createGame();
  for (const action of actions) {
    for (const [b,k] of [...'QWOP'].entries()) {
      if (action & (1<<b)) g.oninputdown(k); else g.oninputup(k);
    }
    g.update(1/30);
  }
  return E.observation(g, actions.length, 7500);
};
assert.deepEqual(trace(Array(20).fill(3)).slice(0,276), trace(Array(20).fill(1)).slice(0,276)); // Q wins over W.
assert.deepEqual(trace(Array(20).fill(12)).slice(0,276), trace(Array(20).fill(4)).slice(0,276)); // O wins over P.
const g = E.createGame();
g.oninputdown('O'); g.update(1/30); g.oninputup('O'); g.update(1/30);
assert.equal(g.leftHip.m_lowerAngle, -1);
assert.equal(g.leftHip.m_upperAngle, 1);

E.handle({op:'init',num_envs:2,limit:7500,death_reward:-1});
let result;
const actions = Array.from({length:200},(_,i)=>(i*7+3)%16);
for (const a of actions) result=E.handle({op:'step',actions:[a,0]});
// Compare only a prefix before any native termination/autoreset.
E.handle({op:'reset'});
for (const a of actions.slice(0,20)) result=E.handle({op:'step',actions:[a,0]});
assert.deepEqual(result[0].obs, trace(actions.slice(0,20)));
assert.deepEqual(E.handle({op:'reset'}).obs[0], start);

E.handle({op:'init',num_envs:1,limit:3,death_reward:-1});
let before = E.info(E.createGame()).distance;
for (let i=1;i<=3;i++) {
  result=E.handle({op:'step',actions:[0]})[0];
  assert(Math.abs(result.reward-(result.distance-before-.01))<1e-12);
  before=result.distance;
}
assert.equal(result.truncated,true);
assert.equal(result.terminated,false);
assert.equal(result.frame,3);
assert.notDeepEqual(result.obs,result.final_obs);
assert.deepEqual(result.obs,start);

E.handle({op:'init',num_envs:1,limit:7500,death_reward:-1});
let frame=0;
do {result=E.handle({op:'step',actions:[4]})[0];frame++;} while(!result.terminated && frame<500);
assert.equal(result.terminated,true);
assert.equal(result.success,false);
assert.equal(result.truncated,false);
assert.deepEqual(result.obs,start);
assert.notDeepEqual(result.final_obs,start);

console.log(JSON.stringify({passed:true, observation_dim:288, actions:16,
  native_failure_frame:frame, checks:['physics timestep','Q/W precedence','O/P precedence',
  'persistent hip limits','batch versus direct engine','hard reset','progress reward',
  'truncation final observation','native failure and autoreset']}));
