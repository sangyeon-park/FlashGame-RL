'use strict';
const {ClopScene}=require('./direct_scene.cjs');
const limit=Number(process.argv[2]||18000);
let worlds=[],autoreset=true,buffer=Buffer.alloc(0),pending=null;
const observation=s=>Buffer.from(s.observation().buffer);
function create(i){if(worlds[i])worlds[i].dispose();worlds[i]=new ClopScene(limit);return worlds[i];}
function packet(data){const n=Buffer.alloc(4);n.writeUInt32LE(data.length);process.stdout.write(n);process.stdout.write(data);}
function run(req){
 const cmd=req.readUInt32LE(0),chunks=[];
 if(cmd===0||cmd===2){
  const count=req.readUInt32LE(4);if(cmd===0)autoreset=!!req.readUInt32LE(8);
  const head=Buffer.alloc(4);head.writeUInt32LE(count);chunks.push(head);
  for(let i=0;i<count;i++)chunks.push(observation(create(i)));
 }else if(cmd===10){
  if(pending)throw Error('Unfinished CUDA controller batch');
  pending=[];const data=Buffer.alloc(4+worlds.length*36*8);data.writeUInt32LE(worlds.length);
  for(let i=0;i<worlds.length;i++){
   const active=!!req[5+2*i];pending.push(active);
   if(active)worlds[i].begin(req[4+2*i]);
   const input=worlds[i].controlInput();for(let k=0;k<36;k++)data.writeDoubleLE(input[k],4+(i*36+k)*8);
  }
  packet(data);return;
 }else if(cmd===1||cmd===11){
  if(cmd===11&&!pending)throw Error('No pending CUDA controller batch');
  const head=Buffer.alloc(4);head.writeUInt32LE(worlds.length);chunks.push(head);
  for(let i=0;i<worlds.length;i++){
   let s=worlds[i];const active=cmd===11?pending[i]:!!req[5+2*i];let reward=0;
   if(active){
    if(cmd===11){const control=[];for(let k=0;k<32;k++)control.push(req.readDoubleLE(4+(i*32+k)*8));reward=s.finish(control);}
    else reward=s.step(req[4+2*i]);
   }
   const stats=s.stats(reward,active),done=!!(stats[1]||stats[2]),reset=done&&autoreset;
   chunks.push(Buffer.from(stats.buffer),observation(s),Buffer.from([+reset]));
   if(reset)chunks.push(observation(create(i)));
  }
  pending=null;
 }else throw Error('Unknown CLOP direct command '+cmd);
 packet(Buffer.concat(chunks));
}
process.stdin.on('data',part=>{
 buffer=Buffer.concat([buffer,part]);while(buffer.length>=4){const n=buffer.readUInt32LE(0);if(buffer.length<4+n)return;
 const request=buffer.subarray(4,4+n);buffer=buffer.subarray(4+n);
 try{run(request);}catch(e){const data=Buffer.from(String(e.stack||e));const head=Buffer.alloc(8);head.writeUInt32LE(0xffffffff);head.writeUInt32LE(data.length,4);process.stdout.write(head);process.stdout.write(data);}
 }
});
