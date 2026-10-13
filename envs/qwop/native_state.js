// Native engine export ABI. Policy selection/scaling belongs in state.py.
// Fixed 288 fields: body, joint, contact, track, key/phase, score/time.
globalThis.qwopObserve=function(g,target,offset,frame,limit,PARTS,bodyList,jointList) {
  let k=offset;
  const torso=bodyList[0].getPosition();
  for(let i=0;i<PARTS.length;i++) {
    const b=bodyList[i],p=b.getPosition(),v=b.getLinearVelocity(),a=b.getAngle();
    target[k++]=i===0?p.x/1000:(p.x-torso.x)/10;target[k++]=p.y/10;
    target[k++]=a/Math.PI;target[k++]=Math.sin(a);target[k++]=Math.cos(a);
    target[k++]=v.x/20;target[k++]=v.y/20;target[k++]=b.m_angularVelocity/10;
  }
  for(const j of jointList) {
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
};
if(typeof module!=='undefined')module.exports=globalThis.qwopObserve;
