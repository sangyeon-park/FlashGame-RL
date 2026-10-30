'use strict';
const fs=require('fs'),{nape:n}=require('../direct_support.cjs');
const d=JSON.parse(fs.readFileSync('games/clop/assets/native/scene.json'));
function rebuild(){
const space=new n.Space(new n.Vec2(0,270),n.Broadphase.SWEEP_AND_PRUNE),bs=[],motors=[];
for(const b of d.bodies){const body=new n.Body(n.BodyType[b.type],new n.Vec2(...b.position));body.zpp_inner.id=b.id;body.userData.name=b.name;
for(const k of ['rotation','angularVel','allowMovement','allowRotation','gravMassScale'])body[k]=b[k];body.velocity=new n.Vec2(...b.velocity);
for(const s of [...b.shapes].reverse()){
const mat=new n.Material(...['elasticity','dynamicFriction','staticFriction','density','rollingFriction'].map(k=>s.material[k]));const filter=new n.InteractionFilter(...['collisionGroup','collisionMask','sensorGroup','sensorMask','fluidGroup','fluidMask'].map(k=>s.filter[k]));
const shape=s.type==='Polygon'?new n.Polygon(s.vertices.map(v=>new n.Vec2(...v)),mat,filter):new n.Circle(s.radius,new n.Vec2(...s.localCOM),mat,filter);shape.zpp_inner.id=s.id;
if(s.fluidEnabled){shape.fluidEnabled=true;shape.fluidProperties=new n.FluidProperties(s.fluid.density,s.fluid.viscosity);}body.shapes.add(shape);}
space.bodies.add(body);bs.push(body);}
for(const c of d.constraints){const args=[bs[c.b1],bs[c.b2]];if(['PivotJoint','WeldJoint'].includes(c.type))args.push(new n.Vec2(...c.anchor1),new n.Vec2(...c.anchor2));if(c.type==='WeldJoint')args.push(c.phase);if(c.type==='AngleJoint')args.push(c.jointMin,c.jointMax);if(c.type==='MotorJoint')args.push(c.rate,c.ratio);
const con=new n[c.type](...args);con.zpp_inner.id=c.id;for(const k of ['active','stiff','frequency','damping','maxForce','maxError','breakUnderForce','breakUnderError','removeOnBreak','ignore'])con[k]=c[k];if(c.type==='AngleJoint')con.ratio=c.ratio;space.constraints.add(con);const index=d.motorIds.indexOf(c.id);if(index>=0)motors[index]=con;}
return {space,bs,motors,named:d.named.map(i=>bs[i])};
}
module.exports={rebuild};
if(require.main===module){const {ClopScene}=require('../direct_scene.cjs');const s=new ClopScene(),r=rebuild();for(let f=0;f<2;f++){let mx=0;for(let i=0;i<30;i++){const a=s.bodies[i],b=r.named[i];for(const k of ['mass','inertia','angularVel','rotation'])mx=Math.max(mx,Math.abs(a[k]-b[k]));}console.log(f,mx);s.space.step(1/480,17,7);r.space.step(1/480,17,7);}s.dispose();r.space.clear();}
