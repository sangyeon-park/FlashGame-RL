'use strict';
const assert=require('assert'),fs=require('fs');
const {ClopScene}=require('../../games/clop/direct_scene.cjs');
const {nape:n}=require('../../games/clop/direct_support.cjs');
const count=Number(process.argv[2]||2000),live=Number(process.argv[3]||8);
function registrations(){return [n.CbType.ANY_BODY.zpp_inner.interactors.length,n.CbType.ANY_SHAPE.zpp_inner.interactors.length,n.CbType.ANY_CONSTRAINT.zpp_inner.constraints.length];}
const initial=registrations(),worlds=Array.from({length:live},()=>new ClopScene()),expected=registrations(),samples=[];
for(let i=0;i<count;i++){
 const row=i%live;for(let t=0;t<2;t++)worlds[row].step((i+t)%16);
 worlds[row].dispose();worlds[row].dispose();worlds[row]=new ClopScene();
 assert.deepStrictEqual(registrations(),expected,'disposed scene left global registrations or removed another live scene');
 if(i%100===0||i===count-1){global.gc();const sample={resets:i+1,heap_mib:process.memoryUsage().heapUsed/2**20,rss_mib:process.memoryUsage().rss/2**20};samples.push(sample);console.log(JSON.stringify(sample));}
}
for(let i=0;i<live;i++){worlds[i].dispose();worlds[i]=null;}global.gc();assert.deepStrictEqual(registrations(),initial);
const steady=samples.filter(x=>x.resets>=301);assert(Math.max(...steady.map(x=>x.heap_mib))-Math.min(...steady.map(x=>x.heap_mib))<24,'post-GC heap failed to stabilize');
const report={passed:true,resets:count,live_worlds:live,initial,final:registrations(),samples,final_heap_mib:process.memoryUsage().heapUsed/2**20};
if(process.argv[4])fs.writeFileSync(process.argv[4],JSON.stringify(report,null,2));
