// Embedded V8 backend. Keep the original float64 Box2D; reconstruct Main.update
// without display/audio work. Initialized after the original registry is loaded.
'use strict';
const R = globalThis.registry, O = globalThis.rendering, G = R.Globals;
const Vec = R['phoenix.Vector'];
const pack = new R['haxe.Unserializer'](globalThis.qwopAssetText).unserialize();
const json = id => JSON.parse(pack.jsons.get(id).bytes.toString());
const textures = {};
for (const entry of Object.values(pack.textures.h)) {
  if (!entry.id.endsWith('.png')) continue;
  const bytes = new Uint8Array(entry.bytes.b), view = new DataView(bytes.buffer);
  textures[entry.id] = {width:view.getUint32(16),height:view.getUint32(20)};
}
class Sprite {
  constructor(options={}) {
    Object.assign(this,options);
    this.pos=options.pos || new Vec(0,0);
    this.size=options.size || new Vec(options.texture?.width || 0,options.texture?.height || 0);
    this.color=options.color || {a:1}; this.component_count=0;
    const components=new Map();
    this._components={get:name=>components.get(name),add:c=>{
      components.set(c.name,c);c.entity=this;c.onadded();
    }};
  }
  add(c) {this.component_count++;this._components.add(c);}
  get_pos() {return this.pos;}
  set_pos(v) {this.pos=v;}
  get_entity() {return this;}
  set_rotation_z(v) {this.rotation_z=v;}
  set_size(v) {this.size=v;}
  set_uv(v) {this.uv=v;}
  set_text(v) {this.text=v;}
  set_viewport(v) {this.viewport=v;}
  set_size_mode() {}
  point_inside() {return false;}
  destroy() {const c=this._components.get('physicsBody');if(c)c.ondestroy();}
}
O.Sprite=Sprite;O.Text=Sprite;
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
let uniqueId=0;
R.Luxe.utils={uniqueid:()=> 'embedded-'+uniqueId++};
const tween={onComplete(){return this;},ease(){return this;}};
O.tween.Actuate.tween=()=>tween;
R.Luxe.audio={volume(){},play(){}};
R.Luxe.resources={cache:{get:id=>({...(textures[id]||{}),set_clamp_s(){},set_clamp_t(){}})}};
const PARTS=['torso','head','leftArm','leftCalf','leftFoot','leftForearm','leftThigh',
  'rightArm','rightCalf','rightFoot','rightForearm','rightThigh','hurdleBase','hurdleTop'];
const JOINTS=['neck','leftShoulder','leftElbow','leftHip','leftKnee','leftAnkle',
  'rightShoulder','rightElbow','rightHip','rightKnee','rightAnkle','hurdleJoint'];
const body=(g,name)=>g[name]._components.get('physicsBody').body;
function createGame() {
  const g=new R.Main();
  Object.assign(g,{gameOver:false,gameEnded:false,jumped:false,jumpLanded:false,fallen:false,
    pause:false,helpUp:false,mute:true,firstClick:true,QDown:false,WDown:false,ODown:false,PDown:false,
    accelerometer:new Vec(0,0,0),initialAcceleration:new Vec(0,0,0),speedArray:[],
    player_atlas_json:json('assets/playercolor.json'),world_camera:new PhysicsCamera({pos:new Vec(-200,-200)}),
    ui_camera:new PhysicsCamera(),uiData:O.importers.texturepacker.TexturePackerJSON.parse(json('assets/UISprites.json'))});
  g.m_world=new R['box2D.dynamics.B2World'](new R['box2D.common.math.B2Vec2'](0,G.gravity),true);
  g.m_world.setContactListener(new R.ContactListener(g));
  g.create_world();g.create_player();g.create_ui();
  g.fastBodies=PARTS.map(name=>body(g,name));
  g.fastJoints=JOINTS.map(name=>g[name]);
  return g;
}
function updateGame(g) {
  // Desktop keyboard mode: accelerometer vectors are permanently zero.
  if (!g.pause && !g.gameEnded) g.scoreTime+=1/30;
  for(let i=0;i<g.floorSprites.length;i++) {
    const b=g.floorSprites[i]._components.get('physicsBody');
    const x=(Math.floor(g.world_camera.get_pos().x/G.screenWidth)+i)*G.screenWidth/G.worldScale;
    if(x!==b.getPosition().x)b.setPosition(x,b.getPosition().y);
  }
  if(!g.fallen)g.head._components.get('physicsBody').applyTorque(-4*(g.head._components.get('physicsBody').getAngle()+.2));
  if(g.QDown) {
    g.rightHip.setMotorSpeed(2.5);g.leftHip.setMotorSpeed(-2.5);
    g.rightShoulder.setMotorSpeed(-2);g.rightElbow.setMotorSpeed(-10);
    g.leftShoulder.setMotorSpeed(2);g.leftElbow.setMotorSpeed(-10);
  } else if(g.WDown) {
    g.rightHip.setMotorSpeed(-2.5);g.leftHip.setMotorSpeed(2.5);
    g.rightShoulder.setMotorSpeed(2);g.rightElbow.setMotorSpeed(10);
    g.leftShoulder.setMotorSpeed(-2);g.leftElbow.setMotorSpeed(10);
  } else {
    g.rightHip.setMotorSpeed(0);g.leftHip.setMotorSpeed(0);
    g.leftShoulder.setMotorSpeed(0);g.rightShoulder.setMotorSpeed(0);
  }
  if(g.ODown) {
    g.rightKnee.setMotorSpeed(2.5);g.leftKnee.setMotorSpeed(-2.5);
    g.leftHip.setLimits(-1,1);g.rightHip.setLimits(-1.3,.7);
  } else if(g.PDown) {
    g.rightKnee.setMotorSpeed(-2.5);g.leftKnee.setMotorSpeed(2.5);
    g.leftHip.setLimits(-1.5,.5);g.rightHip.setLimits(-.8,1.2);
  } else {g.rightKnee.setMotorSpeed(0);g.leftKnee.setMotorSpeed(0);}
  if(g.firstClick && !g.pause)g.m_world.step(.04,5,5);
  const torso=g.torso._components.get('physicsBody');
  if(g.firstClick) {
    if(torso.getWorldCenter().y<-5) {
      g.world_camera.get_pos().set_y(torso.getWorldCenter().y*G.worldScale-210);
      g.ui_camera.get_pos().set_y(torso.getWorldCenter().y*G.worldScale-210);
    } else if(!g.fallen)g.world_camera.get_pos().set_x((torso.getWorldCenter().x+g.world_camera_offset)*G.worldScale);
  }
  if(!g.jumpLanded)g.score=Math.round(torso.getWorldCenter().x)/10;
  // Preserve native contact callbacks and endGame, including landing logic.
  if(g.jumpLanded && !g.gameEnded){g.pause=true;g.endGame();}
  else if(!g.jumpLanded && !g.gameEnded && g.fallen)g.endGame();
}
function observe(g,target,offset,frame,limit) {
  let k=offset;
  const torso=g.fastBodies[0].getPosition();
  for(let i=0;i<PARTS.length;i++) {
    const b=g.fastBodies[i],p=b.getPosition(),v=b.getLinearVelocity(),a=b.getAngle();
    target[k++]=i===0?p.x/1000:(p.x-torso.x)/10;target[k++]=p.y/10;
    target[k++]=a/Math.PI;target[k++]=Math.sin(a);target[k++]=Math.cos(a);
    target[k++]=v.x/20;target[k++]=v.y/20;target[k++]=b.m_angularVelocity/10;
  }
  for(const j of g.fastJoints) {
    target[k++]=j.getJointAngle()/Math.PI;
    target[k++]=(j.m_bodyB.m_angularVelocity-j.m_bodyA.m_angularVelocity)/10;
    target[k++]=j.m_motorSpeed/10;target[k++]=j.m_lowerAngle/Math.PI;target[k++]=j.m_upperAngle/Math.PI;
    target[k++]=+j.m_enableMotor;target[k++]=+j.m_enableLimit;
    target[k++]=j.m_pivotForce.x/100;target[k++]=j.m_pivotForce.y/100;
    target[k++]=j.m_motorForce/100;target[k++]=j.m_limitForce/100;
  }
  target.fill(0,k,k+28);
  for(let c=g.m_world.m_contactList;c;c=c.getNext()) {
    if(!c.isTouching())continue;
    const a=c.getFixtureA().getBody().getUserData(),b=c.getFixtureB().getBody().getUserData();
    const ia=PARTS.indexOf(a),ib=PARTS.indexOf(b);
    if(ia>=0) {if(b==='track')target[k+ia]=1;else if(b==='hurdleTop'||b==='hurdleBase')target[k+14+ia]=1;}
    if(ib>=0) {if(a==='track')target[k+ib]=1;else if(a==='hurdleTop'||a==='hurdleBase')target[k+14+ib]=1;}
  }
  k+=28;
  target[k++]=g.world_camera.get_pos().x/20000;
  for(const f of g.floorSprites)target[k++]=f._components.get('physicsBody').getPosition().x/1000;
  for(const key of ['QDown','WDown','ODown','PDown','jumped','jumpLanded','fallen','gameEnded','started'])target[k++]=+g[key];
  target[k++]=g.score/100;target[k++]=g.scoreTime/3000;target[k++]=frame/(limit||7500);
  if(k!==offset+288)throw Error('Observation size mismatch');
  for(let j=offset;j<k;j++)if(!Number.isFinite(target[j]))throw Error('Nonfinite observation');
}
let games,frames,returns,limit,deathReward,rewardOptions,actions,obs,finalObs,metrics;
function resetAt(i){games[i]=createGame();frames[i]=0;returns[i]=0;}
globalThis.qwopInit=function(n,cap,penalty,options={}) {
  if(!Number.isInteger(n)||n<1)throw Error('Invalid environment count');
  limit=cap;deathReward=penalty;rewardOptions=options;games=Array(n);frames=Array(n);returns=Array(n);
  actions=new Uint8Array(n);obs=new Float32Array(n*288);finalObs=new Float32Array(n*288);
  metrics=new Float64Array(n*9);
  globalThis.qwopActions=actions.buffer;globalThis.qwopObs=obs.buffer;
  globalThis.qwopFinalObs=finalObs.buffer;globalThis.qwopMetrics=metrics.buffer;
  globalThis.qwopReset();
};
globalThis.qwopReset=function() {
  for(let i=0;i<games.length;i++){resetAt(i);observe(games[i],obs,i*288,0,limit);}
};
globalThis.qwopStep=function(activeMask=null) {
  let anyTruncated=false;
  for(let i=0;i<games.length;i++) {
    if(activeMask && !activeMask[i])continue;
    const g=games[i],a=actions[i],start=g.fastBodies[0].getPosition().x/10;
    if(a>15)throw Error('Invalid action');
    g.QDown=!!(a&1);g.WDown=!!(a&2);g.ODown=!!(a&4);g.PDown=!!(a&8);
    updateGame(g);frames[i]++;
    const distance=g.fastBodies[0].getPosition().x/10,ended=!!g.gameEnded;
    const truncated=!ended&&limit!==null&&frames[i]>=limit;
    const success=ended&&!!g.jumpLanded&&!g.fallen;
    const reward=qwopFrameReward(start,distance,ended,success,deathReward,rewardOptions,frames[i],truncated);
    returns[i]+=reward;
    const k=i*9;
    metrics[k]=reward;metrics[k+1]=+ended;metrics[k+2]=+truncated;metrics[k+3]=frames[i];
    metrics[k+4]=distance;metrics[k+5]=g.fastBodies[0].getLinearVelocity().x/10;
    metrics[k+6]=returns[i];metrics[k+7]=+success;metrics[k+8]=g.score;
    if(truncated||ended)observe(g,finalObs,i*288,frames[i],limit);
    if(truncated)anyTruncated=true;
    if(ended||truncated)resetAt(i);
    observe(games[i],obs,i*288,frames[i],limit);
  }
  return anyTruncated;
};
// Reference hooks for differential auditing, never used by the trainer.
globalThis.qwopDebug={games:()=>games,observe,updateGame,R,body,createGame,PARTS,JOINTS};
