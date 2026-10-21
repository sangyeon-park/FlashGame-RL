// Direct execution of the Box2D/game logic extracted from the pinned Flash SWF.
'use strict';
const fs=require('fs'),path=require('path');
const Math=require('./native_math.cjs');
const R=require('./assets/plain_physics.cjs');
const D=require('./display_math.cjs');
const geometry=JSON.parse(fs.readFileSync(path.join(__dirname,'assets/flash_geometry.json')));
const generated=JSON.parse(fs.readFileSync(path.join(__dirname,'assets/flash_generated_geometry.json')));
const templates=Object.fromEntries(generated.bodies.filter(b=>['track','hurdle0','hurdle1'].includes(b.name)).map(b=>[b.name,b]));
const twip=x=>{const n=Math.trunc(x*20);return n===0?0:n/20;};
const bodyNames=['cbody','chead','cluarm','clcalf','clfoot','clfarm','clthigh','cruarm','crcalf','crfoot','crfarm','crthigh','hurdle0','hurdle1'];
const jointNames=['__id3_','lajoint','__id2_','ltjoint','lcjoint','lankle','rajoint','__id1_','rtjoint','rcjoint','rankle','hjoint'];
class FlashScene {
 constructor(limit=7500){
  const aabb=new R.b2AABB();aabb.lowerBound.Set(...geometry.bounds.slice(0,2));aabb.upperBound.Set(...geometry.bounds.slice(2));
  this.world=new R.b2World(aabb,new R.b2Vec2(...geometry.gravity),true);
  this.bodies=[];this.byName={};this.joints=[];this.jointByName={};
  this.display=[];
  this.skew=[];
  this.jointDisplay=geometry.joints.map(j=>j.display.slice());
  this.target=geometry.viewTarget.slice();this.worldDisplay=geometry.worldDisplay.slice();
  this.frames=0;this.limit=limit;this.score=0;this.fallen=false;this.jumped=false;this.landed=false;this.ended=false;this.paused=false;
  this.gameOver=false;this.gameEnding=false;
  this.tracksCreated=0;this.needHurdle=true;this.pitCreated=false;this.return=0;this.first100=-1;
  for(const data of geometry.bodies)this.createBody(data);
  this.initialBodyCount=this.bodies.length;
  for(const data of geometry.joints){
   const jd=new R.b2RevoluteJointDef();
   jd.body1=data.body1<0?this.world.m_groundBody:this.bodies[data.body1];
   jd.body2=data.body2<0?this.world.m_groundBody:this.bodies[data.body2];
   jd.localAnchor1.Set(...data.anchor1);jd.localAnchor2.Set(...data.anchor2);jd.referenceAngle=data.referenceAngle;
   jd.lowerAngle=data.lower;jd.upperAngle=data.upper;jd.maxMotorTorque=data.maxMotorTorque;jd.motorSpeed=data.motorSpeed;
   jd.enableMotor=data.enableMotor;jd.enableLimit=data.enableLimit;jd.collideConnected=data.collideConnected;
   const joint=this.world.CreateJoint(jd);this.joints.push(joint);this.jointByName[data.name]=joint;
  }
  const listener=new R.b2ContactListener();
  Object.defineProperty(listener,'Add',{value:cp=>this.contact(cp)});
  this.world.SetContactListener(listener);
 }
 createBody(data){
   const bd=new R.b2BodyDef();bd.position.Set(data.x,data.y);bd.angle=data.angle;
   bd.userData={name:data.name};bd.linearDamping=data.linearDamping;bd.angularDamping=data.angularDamping;
   bd.allowSleep=!!(data.flags&16);bd.isSleeping=!!(data.flags&8);bd.fixedRotation=!!(data.flags&64);bd.isBullet=!!(data.flags&32);
   const body=this.world.CreateBody(bd);
   for(const shape of data.shapes){
    let def;
    if(shape.type===1){def=new R.b2PolygonDef();def.vertexCount=shape.vertices.length;def.vertices=shape.vertices.map(v=>new R.b2Vec2(...v));}
    else{def=new R.b2CircleDef();def.radius=shape.radius;def.localPosition.Set(...shape.localPosition);}
    def.density=shape.density;def.friction=shape.friction;def.restitution=shape.restitution;def.isSensor=shape.sensor;
    def.filter.categoryBits=shape.category;def.filter.maskBits=shape.mask;def.filter.groupIndex=shape.group;
    def.userData={name:shape.name};body.CreateShape(def);
   }
   if(data.type!==1)body.SetMassFromShapes();
   this.bodies.push(body);this.byName[data.name]=body;
   this.display.push(data.display.slice());
   this.skew.push(Math.atan2(-data.matrix[2],data.matrix[3])-Math.atan2(data.matrix[1],data.matrix[0]));
   return body;
 }
 phantom(name){
  const def=new R.b2BodyDef();def.userData={name};
  this.world.CreateBody(def).SetMassFromShapes();
 }
 recycle(name,x,wrongShapeName=name){
  // Preserve the original seg1.DestroyShape(seg2.shape) call, including the
  // orphaned old shape and the two CreateBody calls per new display Body.
  this.byName[name].DestroyShape(this.byName[wrongShapeName].GetShapeList());
  this.phantom(name);
  const data={...templates.track,name,x:x/40,y:429.8/40,display:templates.track.display.slice(),
   shapes:templates.track.shapes.map(s=>({...s,name}))};
  data.display[0]=x;
  this.createBody(data);this.tracksCreated++;
 }
 terrain(){
  const tile=Math.floor(this.target[0]/1366),names=['track','track1','track2'];
  const targets=[144+Math.floor((tile+1)/3)*1366*3,144+1366+Math.floor(tile/3)*1366*3,144-1366+Math.floor((tile+2)/3)*1366*3];
  const required=[tile+1,tile+2,tile];
  for(let i=0;i<3;i++){
   const body=this.byName[names[i]],display=this.display[this.bodies.indexOf(body)];
   if(this.tracksCreated<required[i]&&display[0]<targets[i]-10)this.recycle(names[i],targets[i],i===1?'track2':names[i]);
  }
  if(this.target[0]>19000&&this.needHurdle){
   this.needHurdle=false;
   for(const name of ['hurdle0','hurdle1']){this.phantom(name);this.createBody(templates[name]);}
   const jd=new R.b2RevoluteJointDef();jd.userData={name:'hjoint'};
   jd.body1=this.byName.hurdle1;jd.body2=this.byName.hurdle0;
   jd.localAnchor1.Set(7.2/40,149.2/40);jd.localAnchor2.Set(41.8/40,.5/40);jd.enableLimit=true;
   this.jointByName.hjoint=this.world.CreateJoint(jd);
  }
  if(this.target[0]>38700&&!this.pitCreated)this.pitCreated=true;
 }
 translate(dx,dy,vx=0,vy=0){
  for(const name of bodyNames.slice(0,12)){
   const b=this.byName[name],p=b.GetPosition();b.SetXForm(new R.b2Vec2(p.x+dx,p.y+dy),b.GetAngle());
   b.SetLinearVelocity(new R.b2Vec2(vx,vy));b.SetAngularVelocity(0);b.WakeUp();
  }
 }
 updateDisplay(start,end){
  for(let i=start;i<end;i++){
   const b=this.bodies[i],d=this.display[i],p=b.GetPosition();
   d[0]=twip(p.x*40);d[1]=twip(p.y*40);d[2]=b.GetAngle()*180/Math.PI%360;
  }
 }
 contact(cp){
  const n1=cp.shape1.GetUserData().name,n2=cp.shape2.GetUserData().name;
  if(this.gameOver||!['track','track1','track2'].includes(n2))return;
  if(['crfarm','chead','clfarm','cruarm'].includes(n1)){
   this.fallen=true;this.gameOver=true;this.score=Math.round(cp.position.x)/10;
   if(this.jumped&&!this.landed)this.landed=true;
  }
  if(['clfoot','crfoot'].includes(n1)){
   if(!this.jumped&&cp.position.x*40>40000-220)this.jumped=true;
   if(this.jumped&&!this.landed){if(cp.position.x*40>40000)this.landed=true;this.score=Math.round(cp.position.x)/10;}
  }
 }
 step(action){
  if(!this.paused){
   this.updateDisplay(0,this.initialBodyCount);
   const worldMatrix=D.matrix([1,0,0,1,...this.worldDisplay]);
   const viewMatrix=D.matrix(geometry.viewMatrix);
   const globalWorld=D.mul(viewMatrix,worldMatrix),worldInverse=D.inverse(globalWorld);
   for(let i=0;i<this.joints.length;i++){
    const j=this.joints[i],meta=geometry.joints[i];
    if(meta.spring){const angle=j.GetJointAngle();j.SetMaxMotorTorque(Math.abs(angle*meta.springConstant+j.GetJointSpeed()*meta.springDamping));j.SetMotorSpeed(angle>0?-1e6:1e6);}
    if(meta.positionInBody){
     const bodyMatrix=D.bodyMatrix(this.display[meta.body1],this.skew[meta.body1]);
     // Ancestor matrices multiply in display-tree order before transforming
     // points; each operation performs the original f32/twip rounding.
     const globalBody=D.mul(viewMatrix,D.mul(worldMatrix,bodyMatrix));
     const p=meta.positionInBody.map(x=>Math.trunc(x*20));
     this.jointDisplay[i]=D.point(worldInverse,D.point(globalBody,p)).map(x=>x/20);
    }
   }
   this.world.Step(.04,5);
   this.updateDisplay(this.initialBodyCount,this.bodies.length);
  }
  this.worldDisplay=[twip(-this.target[0]*.92),twip(-this.target[1])];
  this.controller(action);
  this.frames++;this.action=action;
  if(this.first100<0&&this.byName.cbody.GetPosition().x/10>=100)this.first100=this.frames;
 }
 controller(action=0){
  if(this.landed&&!this.gameOver){this.paused=true;this.gameOver=true;this.ended=true;this.endGame();}
  else if(!this.landed&&this.gameOver&&!this.gameEnding){this.gameEnding=true;this.ended=true;this.endGame();}
  const J=this.jointByName;
  for(const name of ['rankle','lankle']){
   const ix=geometry.joints.findIndex(x=>x.name===name),hip=geometry.joints.findIndex(x=>x.name==='rtjoint');
   const meta=geometry.joints[ix];this.jointSpeed(ix,this.jointDisplay[ix][0]<this.jointDisplay[hip][0]?meta.speed2:meta.speed1);
  }
  const head=this.byName.chead;head.ApplyTorque(-400*(head.GetAngle()+.2));
  this.target[0]=twip(this.byName.cbody.GetWorldCenter().x*40);
  if(!this.gameOver)this.score=Math.round(this.target[0]/40)/10;
  this.terrain();
  this.setFlag('thighFlag',action&1?true:action&2?false:null);
  this.setFlag('armFlag',action&1?true:action&2?false:null);
  if(action&4){this.setFlag('calfFlag',true);J.ltjoint.SetLimits(-1,1);J.rtjoint.SetLimits(-1.3,.7);}
  else if(action&8){this.setFlag('calfFlag',false);J.ltjoint.SetLimits(-1.5,.5);J.rtjoint.SetLimits(-.8,1.2);}
  else{J.lcjoint.SetMotorSpeed(0);J.rcjoint.SetMotorSpeed(0);}
 }
 observation(){
  const out=[],tx=this.byName.cbody.GetPosition().x;
  for(let i=0;i<bodyNames.length;i++){
   const b=this.byName[bodyNames[i]];
   if(!b){out.push(...Array(8).fill(0));continue;}
   const p=b.GetPosition(),v=b.GetLinearVelocity(),a=b.GetAngle();
   out.push(i===0?p.x/1000:(p.x-tx)/10,p.y/10,a/Math.PI,Math.sin(a),Math.cos(a),v.x/20,v.y/20,b.m_angularVelocity/10);
  }
  for(const name of jointNames){
   const j=this.jointByName[name];
   if(!j){out.push(...Array(11).fill(0));continue;}
   out.push(j.GetJointAngle()/Math.PI,(j.m_body2.m_angularVelocity-j.m_body1.m_angularVelocity)/10,j.m_motorSpeed/10,
    j.m_lowerAngle/Math.PI,j.m_upperAngle/Math.PI,+j.m_enableMotor,+j.m_enableLimit,j.m_pivotForce.x/100,j.m_pivotForce.y/100,j.m_motorForce/100,j.m_limitForce/100);
  }
  const contacts=Array(28).fill(0);
  for(let c=this.world.m_contactList;c;c=c.GetNext())if(c.GetManifoldCount()>0){
   const n1=c.GetShape1().GetUserData().name,n2=c.GetShape2().GetUserData().name;
   for(const [name,other] of [[n1,n2],[n2,n1]]){
    const i=bodyNames.indexOf(name);
    if(i>=0){if(['track','track1','track2'].includes(other))contacts[i]=1;if(['hurdle0','hurdle1'].includes(other))contacts[14+i]=1;}
   }
  }
  out.push(...contacts,-this.worldDisplay[0]/20000,...['track','track1','track2'].map(n=>this.byName[n].GetPosition().x/1000),
   ...[1,2,4,8].map(m=>+(!!(this.action&m))),+this.jumped,+this.landed,+this.fallen,+this.ended,1,this.score/100,this.frames/30/3000,this.frames/this.limit);
  return Array.from(new Float32Array(out));
 }
 reward(targetSpeed=3){
  const torso=this.byName.cbody,head=this.byName.chead,floor=this.byName.track;
  const shape=floor.GetShapeList();let top=Infinity;
  for(let i=0;i<shape.m_vertexCount;i++)top=Math.min(top,floor.GetWorldPoint(shape.m_vertices[i]).y);
  const height=(top-head.GetWorldCenter().y)/10,deficit=Math.max(1.3-height,0)/1.3*4;
  const heightFactor=Math.exp(-Math.LN10*deficit*deficit),upright=Math.max(0,Math.min((-Math.sin(torso.GetAngle())+1)/1.9,1));
  let mass=0,momentum=0,quality=0;
  for(const name of bodyNames.slice(0,12)){const b=this.byName[name];mass+=b.GetMass();momentum+=b.GetMass()*b.GetLinearVelocity().x;}
  const speed=.04*30/10*momentum/mass,ratio=Math.max(0,Math.min(speed/targetSpeed,1));
  const names=['lajoint','rajoint','ltjoint','rtjoint','lcjoint','rcjoint'],caps=[1000,1000,6000,6000,3000,3000];
  for(let i=0;i<6;i++){const e=this.jointByName[names[i]].m_motorForce/caps[i];quality+=Math.max(0,1-e*e);}
  return heightFactor*upright*(.8+.2*quality/6)*ratio*ratio;
 }
 setFlag(flag,value){
  for(let i=0;i<this.joints.length;i++)if(geometry.joints[i].speedFlag===flag){
   const m=geometry.joints[i];
   if(value===null){if(!['__id1_','__id2_'].includes(m.name))this.joints[i].SetMotorSpeed(0);}
   else this.jointSpeed(i,value?m.speed2:m.speed1);
  }
 }
 jointSpeed(i,speed){
  const j=this.joints[i];j.SetMotorSpeed(speed);j.m_body1.WakeUp();j.m_body2.WakeUp();
 }
 endGame(){for(const name of ['rtjoint','ltjoint','rcjoint','lcjoint','rajoint','lajoint']){
  const j=this.jointByName[name];j.SetMotorSpeed(0);j.EnableMotor(false);
  if(['rcjoint','lcjoint','rajoint','lajoint'].includes(name))j.EnableLimit(false);
 }}
}
module.exports={FlashScene,R,geometry};
if(require.main===module){
 const s=new FlashScene();
 console.log('masses',s.bodies.map((b,i)=>[geometry.bodies[i].name,b.m_mass,geometry.bodies[i].mass]));
 const started=performance.now();
 for(let i=0;i<100;i++){s.step(4);if(i<3||s.ended)console.log(i+1,s.byName.cbody.GetPosition(),s.byName.cbody.GetAngle(),s.ended);if(s.ended)break;}
 console.log('milliseconds',performance.now()-started);
}
