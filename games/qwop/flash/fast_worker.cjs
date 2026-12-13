'use strict';
const {FlashScene,R}=require('./fast_scene.cjs');
const limit=Number(process.argv[2]||7500);
const targetSpeed=process.argv[3]===undefined?3:Number(process.argv[3]);
if(!Number.isFinite(targetSpeed)||targetSpeed<=0)throw Error('Invalid reward target speed');
let scenes=[],autoreset=true,pending=Buffer.alloc(0);
class Packet {
 constructor(){this.parts=[];}
 u32(n){const b=Buffer.allocUnsafe(4);b.writeUInt32LE(n);this.parts.push(b);}
 byte(n){this.parts.push(Buffer.from([n]));}
 floats(values){const b=Buffer.allocUnsafe(values.length*4);for(let i=0;i<values.length;i++)b.writeFloatLE(values[i],i*4);this.parts.push(b);}
 finish(){return Buffer.concat(this.parts);}
}
function request(data){
 const command=data.readUInt32LE(0),out=new Packet();
 if(command===0||command===2){
  const n=data.readUInt32LE(4);if(n<1||n>4096)throw Error('Invalid world count');
  if(command===0)autoreset=!!data.readUInt32LE(8);
  scenes=Array.from({length:n},()=>new FlashScene(limit));out.u32(n);
  for(const s of scenes)out.floats(s.observation());
 }else if(command===1){
  if(data.length!==4+2*scenes.length)throw Error('Invalid action packet');out.u32(scenes.length);
  for(let i=0;i<scenes.length;i++){
   const action=data[4+2*i],active=!!data[5+2*i],s=scenes[i];
   if(action>15)throw Error('Invalid key mask');
   if(active)s.step(action);
   const reward=active?s.reward(targetSpeed):0;s.return+=reward;
   const done=active&&(s.ended||s.frames>=limit),success=s.landed&&!s.fallen;
   out.floats([reward,+done,s.frames,s.return,s.byName.cbody.GetPosition().x/10,s.score,+success,s.first100,s.byName.cbody.GetLinearVelocity().x/10]);
   out.floats(s.observation());out.byte(+(done&&autoreset));
   if(done&&autoreset){scenes[i]=new FlashScene(limit);out.floats(scenes[i].observation());}
  }
 }else if(command===3){
  const s=scenes[0];return Buffer.from(JSON.stringify({tracksCreated:s.tracksCreated,bodyCount:s.world.m_bodyCount,jointCount:s.world.m_jointCount,needHurdle:s.needHurdle,pitCreated:s.pitCreated}));
 }else if(command===4){scenes[0].translate(...Array.from({length:4},(_,i)=>data.readDoubleLE(4+i*8)));
 }else if(command===5){scenes[0].controller();
 }else if(command===6){
  const names=['cbody','chead','cluarm','clcalf','clfoot','clfarm','clthigh','cruarm','crcalf','crfoot','crfarm','crthigh'];
  const body=scenes[0].byName[names[data.readUInt32LE(4)]];
  body.SetXForm(new R.b2Vec2(data.readDoubleLE(8),data.readDoubleLE(16)),body.GetAngle());body.WakeUp();
 }else throw Error('Unknown command');
 return out.finish();
}
function emit(data){const size=Buffer.allocUnsafe(4);size.writeUInt32LE(data.length);process.stdout.write(Buffer.concat([size,data]));}
process.stdin.on('data',chunk=>{
 pending=Buffer.concat([pending,chunk]);
 while(pending.length>=4&&pending.length>=4+pending.readUInt32LE(0)){
  const n=pending.readUInt32LE(0),data=pending.subarray(4,4+n);pending=pending.subarray(4+n);
  try{emit(request(data));}catch(error){const msg=Buffer.from(String(error.stack)),header=Buffer.alloc(8);header.writeUInt32LE(0xffffffff);header.writeUInt32LE(msg.length,4);process.stdout.write(Buffer.concat([header,msg]));}
 }
});
