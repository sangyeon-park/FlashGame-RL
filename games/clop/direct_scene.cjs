'use strict';
const {nape:n,Math,FlxG}=require('./direct_support.cjs');
const {Horse,PhysicsData}=require('./assets/direct_game.cjs');
const names=['body1','body2','body3','body4','head',
 'rfleg1','rfleg2','rfleg3','rfleg4','lfleg1','lfleg2','lfleg3','lfleg4',
 'rbleg1','rbleg2','rbleg3','rbleg4','lbleg1','lbleg2','lbleg3','lbleg4',
 'tail1','tail2','tail3','tail4','hair1','hair2','hair3','hair4','hair5'];
const motorNames=['rf','lf','rb','lb','b'].flatMap(p=>[1,2,3,4].map(i=>'j_'+p+i+'m'));
function registryLists(){return [n.CbType.ANY_BODY.zpp_inner.interactors,
 n.CbType.ANY_SHAPE.zpp_inner.interactors,n.CbType.ANY_CONSTRAINT.zpp_inner.constraints];}
class ClopScene {
 constructor(limit=18000){
  // Historical Nape keeps strong global CbType registrations even for bodies
  // outside a Space. Include discarded PhysicsData templates and Space's
  // internal world body, not just the visible horse/ground objects.
  const registries=registryLists(),heads=registries.map(list=>list.head);
  this.limit=limit;this.space=new n.Space(new n.Vec2(0,270),n.Broadphase.SWEEP_AND_PRUNE);
  const filter=new n.InteractionFilter(128,0,0,3439329279,8,8);
  const air=new n.Body(n.BodyType.STATIC);
  const shape=new n.Polygon(n.Polygon.rect(-4000,-1000,8000,2000),new n.Material(0,.5,.5,1),filter);
  air.shapes.add(shape);air.userData.name='air';shape.fluidEnabled=true;shape.fluidProperties=new n.FluidProperties(0,2.5);this.space.bodies.add(air);
  const ground=PhysicsData.createBody('piecesofground');ground.position=new n.Vec2(-3187,373);this.space.bodies.add(ground);
  this.horse=new Horse(210,110,this.space);this.bodies=names.map(k=>this.horse.bodyArray[k]);this.motors=motorNames.map(k=>this.horse[k]);
  this.mask=0;this.frames=0;this.epReturn=0;this.startX=this.x;this.score=0;this.alive=true;this.ended=false;this.success=false;this.lame=false;
  this.frontCount=0;this.frontRow=0;this.groundContacts=0;this.noContacts=0;this.time=0;this.paused=false;
  const any=new n.OptionType(n.CbType.ANY_BODY);
  this.space.listeners.add(new n.InteractionListener(n.CbEvent.BEGIN,n.InteractionType.COLLISION,any,any,c=>this.collisionBegin(c)));
  this.space.listeners.add(new n.InteractionListener(n.CbEvent.END,n.InteractionType.COLLISION,any,any,c=>this.collisionEnd(c)));
  // ONGOING handles only sound/puff rendering. Retain the listener to preserve
  // callback ordering; no physical state changes occur in that handler.
  this.space.listeners.add(new n.InteractionListener(n.CbEvent.ONGOING,n.InteractionType.COLLISION,any,any,()=>{}));
  this._ownedRegistrations=registries.map((list,i)=>{
   const entries=[];for(let node=list.head;node!==heads[i];node=node.next)entries.push(node.elt);
   return {list,entries};
  });
 }
 get x(){return this.horse._body2.position.x;}
 collisionBegin(c){
  if(!c.arbiters.iterator().hasNext())return;
  const b1=c.int1.castBody,b2=c.int2.castBody,arb=c.arbiters.iterator().next();
  if(b1.userData.name==='ground') {this.groundContacts++;if(b2.userData.name==='hair')this.die();}
  const it=arb.collisionArbiter.contacts.iterator();
  if(this.alive)while(it.hasNext()){
   const contact=it.next();
   if(b2.userData.name==='foot'&&contact.fresh){const score=(contact.position.x-242)/77*-1;if(score>this.score&&!this.lame)this.score=score;}
  }
 }
 collisionEnd(c){if(c.int1.castBody.userData.name==='ground')this.groundContacts--;}
 die(){if(this.ended)return;this.horse._controlsEnabled=false;this.alive=false;for(const key of motorNames.slice(0,16).concat(['j_b1m','j_b2m']))this.horse[key].active=false;this.ended=true;}
 begin(mask){
  if(this.ended||this.frames>=this.limit)throw Error('Step after terminal state requires reset');
  const before=this.x;FlxG.elapsed=.016;FlxG.keys.previous=this.mask;FlxG.keys.mask=mask;
  if(!this.paused)this.time+=.016;
  if(FlxG.keys.justPressed('H')||FlxG.keys.justPressed('K')){this.frontCount++;this.frontRow++;}
  if(FlxG.keys.justPressed('J')||FlxG.keys.justPressed('L')){this.frontCount-=2;this.frontRow=0;}
  this.frontCount=Math.max(-50,this.frontCount);
  if(this.frontCount>100&&this.frontRow>5&&!this.lame){this.lame=true;for(const key of motorNames.slice(8,16))this.horse[key].active=false;}
  const x=this.x,y=this.horse._body2.position.y;
  if(x< -7600&&!this.paused){this.horse._controlsEnabled=false;this.paused=true;this.success=true;this.ended=true;}
  if(x<5770&&x> -6060&&y>530&&this.horse._controlsEnabled)this.die();
  if(!this.paused)for(let i=0;i<8;i++)this.space.step(1/480,17,7);
  if(this.groundContacts===0)this.noContacts++;else this.noContacts=0;
  this.previousMask=this.mask;this.mask=mask;this.pendingReward=(before-this.x)/48;
 }
 finish(control=null){
  if(control){
   for(let i=0;i<4;i++){const e=this.horse._effectors[i];e.phase=control[3*i];e.targetPhase=control[3*i+1];this.horse._standTimers[i]=control[3*i+2];}
   for(let i=0;i<20;i++)this.motors[i].rate=control[12+i];
  }else this.cpuControls();
  this.frames++;this.epReturn+=this.pendingReward;return this.pendingReward;
 }
 step(mask){this.begin(mask);return this.finish();}
 cpuControls(){
  const h=this.horse,bits=[4,1,2,8];h.ff+=.016;
  if(h._controlsEnabled)for(let i=0;i<4;i++){
   const down=!!(this.mask&bits[i]),before=!!(this.previousMask&bits[i]);
   if(down&&!before){h._standTimers[i]=0;h._effectors[i].targetPhase=.5;}
   if(!down&&before)h._effectors[i].targetPhase=1;
   if(!down)h._standTimers[i]+=.016;
  }
  // Original physical controller functions, without sprite/audio bookkeeping.
  for(const e of h._effectors)e.update();h.calculateAngles();h.reach();
 }
 controlInput(){
  const result=this.bodies.slice(0,21).map(b=>b.rotation);
  for(let i=0;i<4;i++){const e=this.horse._effectors[i];result.push(e.phase,e.targetPhase,this.horse._standTimers[i]);}
  result.push(this.mask,this.previousMask,this.horse._controlsEnabled?1:0);
  return result;
 }
 observation(){
  const out=[],origin=this.x;
  for(const b of this.bodies){const p=b.position,v=b.velocity,a=b.rotation;out.push((p.x-origin)/48,p.y/480,a/Math.PI,Math.sin(a),Math.cos(a),v.x/480,v.y/480,b.angularVel/20,b.arbiters.length/10);}
  for(const m of this.motors)out.push(m.rate/100,m.maxForce/28500,m.active?1:0);
  for(let i=0;i<4;i++){const e=this.horse._effectors[i];out.push(e.phase,e.targetPhase,this.horse._standTimers[i]);}
  out.push(origin/8000,this.score/100,this.frontCount/100,this.frontRow/100,this.lame?1:0,this.alive?1:0,this.paused?1:0,this.horse._controlsEnabled?1:0,this.groundContacts/30,this.noContacts/60);
  for(let i=0;i<4;i++)out.push(this.mask&(1<<i)?1:0);
  out.push(this.frames/this.limit,this.time/300);
  return Float32Array.from(out);
 }
 stats(reward,active=true){return Float32Array.from([reward,active&&this.ended?1:0,active&&!this.ended&&this.frames>=this.limit?1:0,this.frames,this.epReturn,(this.startX-this.x)/48,this.score,this.success?1:0,-this.horse._body2.velocity.x/48]);}
 dispose(){
  if(this._disposed)return;
  this.space.clear();
  // Space.clear removes simulation membership/listeners, but does not destroy
  // CbType memberships. Unregister only this scene's allocations; other live
  // worlds and their contacts/pools must remain untouched. The internal world
  // body's cbTypes list is already empty, so clearing public cbTypes alone
  // cannot remove its stale global registration.
  for(const {list,entries} of this._ownedRegistrations)for(const entry of entries)list.remove(entry);
  this._ownedRegistrations=[];this._disposed=true;
 }
}
module.exports={ClopScene,names,motorNames};
