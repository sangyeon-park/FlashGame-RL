// Headless adapter: the downloaded game retains its Box2D and Main methods.
// Only display/audio services and the automatic application bootstrap are replaced.
'use strict';
const fs = require('fs');
const vm = require('vm');
const zlib = require('zlib');
const path = require('path');
const readline = require('readline');
const crypto = require('crypto');
const assets = path.join(__dirname, 'assets', 'qwop');
const EXPECTED = 'da9b65116d3a2ce36e8a6617ae2c9d16da8519b9ed38ae3d4ff31d7cef5b1e21';
const source = fs.readFileSync(path.join(assets, 'QWOP.min.js'), 'utf8');
if (crypto.createHash('sha256').update(source).digest('hex') !== EXPECTED)
  throw Error('QWOP source changed; inspect the new version before using this adapter.');
if (source.split('u.main()').length !== 2) throw Error('Unexpected bootstrap');
const context = vm.createContext({window: {location: {host: 'localhost'}, performance: {now: () => 0}}});
vm.runInContext(source.replace('u.main()', 'globalThis.registry=i,globalThis.rendering=o'), context);
const R = context.registry, O = context.rendering, G = R.Globals;
const Vec = R['phoenix.Vector'], Rect = R['phoenix.Rectangle'];
const assetData = fs.readFileSync(path.join(assets, 'assetbundle.parcel'));
if (crypto.createHash('sha256').update(assetData).digest('hex') !==
    '3bee77a8d76ddc08225910d343578af3f2974e407e1faacbf3528733a7db0a83')
  throw Error('QWOP assets changed; inspect before using this adapter.');
const pack = new R['haxe.Unserializer'](zlib.inflateSync(assetData).toString()).unserialize();
// JSON arrays must belong to the game realm: TexturePacker uses instanceof Array.
// Host-realm arrays otherwise select its hash parser and reorder numeric indices.
const gameJSON = vm.runInContext('JSON', context);
const json = id => gameJSON.parse(pack.jsons.get(id).bytes.toString());
const textures = {};
for (const entry of Object.values(pack.textures.h)) {
  const data = Buffer.from(entry.bytes.b);
  if (entry.id.endsWith('.png')) textures[entry.id] = {width:data.readUInt32BE(16), height:data.readUInt32BE(20)};
}

class Sprite {
  constructor(options = {}) {
    Object.assign(this, options);
    this.pos = options.pos || new Vec(0, 0);
    this.size = options.size || new Vec(options.texture?.width || 0, options.texture?.height || 0);
    this.color = options.color || {a: 1};
    this.component_count = 0;
    const components = new Map();
    this._components = {get: name => components.get(name), add: c => {
      components.set(c.name, c); c.entity = this; c.onadded();
    }};
  }
  add(c) { this.component_count++; this._components.add(c); }
  get_pos() { return this.pos; }
  set_pos(v) { this.pos = v; }
  get_entity() { return this; }
  set_rotation_z(v) { this.rotation_z = v; }
  set_size(v) { this.size = v; }
  set_uv(v) { this.uv = v; }
  set_text(v) { this.text = v; }
  set_viewport(v) { this.viewport = v; }
  set_size_mode() {}
  point_inside() { return false; }
  destroy() { const c = this._components.get('physicsBody'); if (c) c.ondestroy(); }
}
O.Sprite = Sprite; O.Text = Sprite;
// Camera position affects recycled physical floor tiles. Retain the bounds
// listener from luxe.Camera.set_pos_from_transform even without rendering.
class PhysicsCamera extends Sprite {
  constructor(options={}) {
    super(options);
    this.viewport={w:G.screenWidth,h:G.screenHeight};
    Vec.Listen(this.pos,()=>this.clampPosition());
  }
  set_pos(v) {this.pos=v;Vec.Listen(v,()=>this.clampPosition());this.clampPosition();return v;}
  clampPosition() {
    if(!this.bounds)return;
    const t=this.pos,e=this.viewport.w,s=this.viewport.h,i=e/2,n=s/2;
    let r=t.x,a=t.y;
    if(r<this.bounds.x)r=this.bounds.x;
    if(a<this.bounds.y)a=this.bounds.y;
    if(r+i>this.bounds.w-e)r=this.bounds.w-e-i;
    if(a+n>this.bounds.h-s)a=this.bounds.h-s-n;
    const previous=t.ignore_listeners;
    t.ignore_listeners=true;t.set_xy(r,a);t.ignore_listeners=previous;
  }
}
let uniqueId = 0;
R.Luxe.utils = {uniqueid: () => 'headless-' + uniqueId++};
const tween = {onComplete() {return this;}, ease() {return this;}};
O.tween.Actuate.tween = () => tween;
R.Luxe.audio = {volume() {}, play() {}};
R.Luxe.resources = {cache: {get: id => {
  const t = textures[id] || {};
  return {width: t.width, height: t.height, set_clamp_s() {}, set_clamp_t() {}};
}}};

const PARTS = ['torso','head','leftArm','leftCalf','leftFoot','leftForearm','leftThigh',
  'rightArm','rightCalf','rightFoot','rightForearm','rightThigh','hurdleBase','hurdleTop'];
const JOINTS = ['neck','leftShoulder','leftElbow','leftHip','leftKnee','leftAnkle',
  'rightShoulder','rightElbow','rightHip','rightKnee','rightAnkle','hurdleJoint'];
const body = (g, name) => g[name]._components.get('physicsBody').body;
function createGame() {
  const g = new R.Main();
  Object.assign(g, {gameOver: false, gameEnded: false, jumped: false, jumpLanded: false,
    fallen: false, pause: false, helpUp: false, mute: true, firstClick: true,
    QDown: false, WDown: false, ODown: false, PDown: false,
    accelerometer: new Vec(0,0,0), initialAcceleration: new Vec(0,0,0),
    speedArray: [], player_atlas_json: json('assets/playercolor.json'),
    world_camera: new PhysicsCamera({pos: new Vec(-200,-200)}), ui_camera: new PhysicsCamera(),
    uiData: O.importers.texturepacker.TexturePackerJSON.parse(json('assets/UISprites.json'))});
  g.m_world = new R['box2D.dynamics.B2World'](new R['box2D.common.math.B2Vec2'](0,G.gravity), true);
  g.m_world.setContactListener(new R.ContactListener(g));
  g.create_world(); g.create_player(); g.create_ui();
  // Each episode has a fresh world: soft resets retain solver/static history.
  return g;
}
function observation(g, frame, limit) {
  const torso = body(g, 'torso').getPosition();
  const obs = [];
  // 14 bodies x 8. Torso x is absolute (track is not translation invariant).
  for (const name of PARTS) {
    const b = body(g,name), p = b.getPosition(), v = b.getLinearVelocity(), a = b.getAngle();
    obs.push((name === 'torso' ? p.x / 1000 : (p.x-torso.x) / 10), p.y/10,
      a/Math.PI, Math.sin(a), Math.cos(a), v.x/20, v.y/20, b.m_angularVelocity/10);
  }
  // 12 joints x 11: O/P limits persist after the keys are released.
  for (const name of JOINTS) {
    const j = g[name];
    obs.push(j.getJointAngle()/Math.PI, (j.m_bodyB.m_angularVelocity-j.m_bodyA.m_angularVelocity)/10, j.m_motorSpeed/10,
      j.m_lowerAngle/Math.PI, j.m_upperAngle/Math.PI, +j.m_enableMotor, +j.m_enableLimit,
      j.m_pivotForce.x/100, j.m_pivotForce.y/100, j.m_motorForce/100, j.m_limitForce/100);
  }
  // 14 ground contacts + 14 obstacle contacts (touching, not mere broadphase overlap).
  const ground = Array(14).fill(0), obstacle = Array(14).fill(0);
  for (let c=g.m_world.m_contactList; c; c=c.getNext()) {
    if (!c.isTouching()) continue;
    const a = c.getFixtureA().getBody().getUserData(), b = c.getFixtureB().getBody().getUserData();
    for (const [name, other] of [[a,b],[b,a]]) {
      const i = PARTS.indexOf(name);
      if (i < 0) continue;
      if (other === 'track') ground[i] = 1;
      if (other === 'hurdleTop' || other === 'hurdleBase') obstacle[i] = 1;
    }
  }
  obs.push(...ground, ...obstacle);
  // Camera moves the three physical track tiles before the next physics step.
  obs.push(g.world_camera.get_pos().x/20000);
  for (const floor of g.floorSprites) obs.push(floor._components.get('physicsBody').getPosition().x/1000);
  obs.push(+g.QDown,+g.WDown,+g.ODown,+g.PDown,+g.jumped,+g.jumpLanded,+g.fallen,
    +g.gameEnded,+g.started, g.score/100, g.scoreTime/3000, frame/(limit || 7500));
  if (obs.length !== 288 || !obs.every(Number.isFinite)) throw Error('Invalid QWOP observation');
  return obs;
}
function info(g) {
  const b = body(g,'torso');
  return {distance: b.getPosition().x/10, score: g.score,
    velocity: b.getLinearVelocity().x/10, success: !!g.gameEnded && !!g.jumpLanded && !g.fallen,
    terminated: !!g.gameEnded, fallen: !!g.fallen};
}
const qwopFrameReward = require('./qwop_reward.js');
let games = [], frames = [], returns = [], limit = null, deathReward = -1, rewardOptions = {};
function resetAt(i) {games[i]=createGame(); frames[i]=0; returns[i]=0;}
function handle(cmd) {
  if (cmd.op === 'init') {
    limit=cmd.limit; deathReward=cmd.death_reward; rewardOptions=cmd.reward_options || {};
    games=Array(cmd.num_envs); frames=Array(cmd.num_envs); returns=Array(cmd.num_envs);
    for (let i=0;i<games.length;i++) resetAt(i);
    return {obs: games.map((g,i)=>observation(g,frames[i],limit))};
  }
  if (cmd.op === 'reset') {
    for (let i=0;i<games.length;i++) resetAt(i);
    return {obs: games.map((g,i)=>observation(g,frames[i],limit))};
  }
  if (cmd.op === 'step') {
    if (cmd.actions.length !== games.length) throw Error('Action batch mismatch');
    return games.map((g,i)=>{
      const action=cmd.actions[i];
      if (!Number.isInteger(action) || action<0 || action>15) throw Error('Invalid key mask');
      const previous=info(g).distance;
      for (const [bit,key] of ['Q','W','O','P'].entries()) {
        if (action & (1<<bit)) g.oninputdown(key); else g.oninputup(key);
      }
      g.update(1/30); frames[i]++;
      const result=info(g);
      result.frame=frames[i];
      result.truncated=!result.terminated && limit !== null && frames[i]>=limit;
      // Progress in meters, a small simulation-time cost, death penalty, clear bonus.
      result.reward=qwopFrameReward(previous,result.distance,result.terminated,result.success,deathReward,rewardOptions,frames[i],result.truncated);
      returns[i]+=result.reward; result.ep_return=returns[i];
      result.final_obs=observation(g,frames[i],limit);
      if (result.terminated || result.truncated) resetAt(i);
      result.obs=observation(games[i],frames[i],limit);
      return result;
    });
  }
  if (cmd.op === 'close') process.exit(0);
  throw Error('Unknown command');
}
if (require.main === module) {
  readline.createInterface({input:process.stdin, crlfDelay:Infinity}).on('line',line=>{
    try {process.stdout.write(JSON.stringify({result:handle(JSON.parse(line))})+'\n');}
    catch(e) {process.stdout.write(JSON.stringify({error:e.stack})+'\n');}
  });
}
module.exports = {createGame, observation, info, handle, PARTS, JOINTS, R};
