'use strict';
// CPU is used once to create the original scene. No CPU integration, collision
// detection, fluid calculation or constraint solve is involved after export.
process.env.CLOP_GPU_EXPORT='1';
const fs=require('fs'),path=require('path'),crypto=require('crypto');
const {ClopScene}=require('./direct_scene.cjs'),support=require('./direct_support.cjs');
const {Compiler}=require('./gpu_compile.cjs');
const NATIVES=['unsupported','sin','cos','tan','asin','acos','atan','atan2','exp','log','sqrt','abs','min','max','floor','ceil','round','pow','isNaN','isFinite','invSqrt','bind','hasOwn','push','pop','splice','slice','indexOf','call','apply','Array','Object','Number','Boolean','String','parseInt'];
const ARRAY_BASE=1<<19;
function exportGpu(folder,limit=18000){
 const compiler=new Compiler(support.gpuBuild.analysis),program=compiler.compile();
 const scene=new ClopScene(limit),root=support.gpuGlobals.clopMakeGpuState(scene,JSON.parse(fs.readFileSync(path.join(__dirname,'assets/control_tables.json'),'utf8')));
 const ids=new Map(),objects=[],headers=[],entries=[],captures=[],native=new Map(),unknown=new Map();
 for(let i=1;i<NATIVES.length;i++){let name=NATIVES[i],fn=support.Math[name];if(typeof fn==='function')native.set(fn,i);}
 const map=(fn,name)=>{if(fn)native.set(fn,NATIVES.indexOf(name));};
 map(support.gpuGlobals.clopInvSqrt,'invSqrt');map(support.gpuGlobals.$bind,'bind');
 for(const [fn,name]of [[Object.hasOwn,'hasOwn'],[Object.prototype.hasOwnProperty,'hasOwn'],[Array.prototype.push,'push'],[Array.prototype.pop,'pop'],[Array.prototype.splice,'splice'],[Array.prototype.slice,'slice'],[Array.prototype.indexOf,'indexOf'],[Function.prototype.call,'call'],[Function.prototype.apply,'apply'],[Array,'Array'],[Object,'Object'],[Number,'Number'],[Boolean,'Boolean'],[String,'String'],[parseInt,'parseInt'],[isNaN,'isNaN'],[isFinite,'isFinite']])map(fn,name);
 const buffer=new ArrayBuffer(8),dv=new DataView(buffer);
 const tagged=(tag,payload=0)=>BigInt(tag)*0x1000000000000n+BigInt(payload);
 function value(v){
  if(v===undefined)return tagged(0xfffb);if(v===null)return tagged(0xfffc);
  if(typeof v==='boolean')return tagged(0xfffd,v?1:0);
  if(typeof v==='number'){dv.setFloat64(0,v,true);return dv.getBigUint64(0,true);}
  if(typeof v==='string')return tagged(0xfffa,compiler.str(v));
  if(typeof v!=='object'&&typeof v!=='function')throw Error('Cannot export '+typeof v);
  return tagged(0xfff9,object(v));
 }
 function object(v){
  if(v===null||v===Object.prototype||v===Function.prototype)return 0;
  if(ids.has(v))return ids.get(v);
  const id=objects.length+1;ids.set(v,id);objects.push(v);headers[id]=null;return id;
 }
 const globalId=object(support.gpuGlobals),rootId=object(root);
 for(let index=0;index<objects.length;index++){
  const v=objects[index],id=index+1,isFn=typeof v==='function',bound=isFn&&Object.hasOwn(v,'scope')&&Object.hasOwn(v,'method');
  let kind=Array.isArray(v)?2:isFn?1:0,code=v.__gpuId??-1,offset=captures.length,count=0;
  if(bound)kind=3;
  else if(isFn&&native.has(v)){kind=4;code=native.get(v);}
  else if(isFn&&code<0){kind=4;code=0;unknown.set(v.name||v.toString().slice(0,50),(unknown.get(v.name)||0)+1);}
  if(isFn&&v.__gpuCaptures&&!bound){const values=v.__gpuCaptures();for(const x of values)captures.push(value(x));count=values.length;}
  headers[id]=[object(Object.getPrototypeOf(v)),kind,code,offset,count,Array.isArray(v)?v.length:0,0,0];
  for(const key of Object.getOwnPropertyNames(v)){
   if(key==='__gpuId'||key==='__gpuCaptures'||key==='length'&&(isFn||Array.isArray(v))||key==='name'&&isFn||key==='arguments'||key==='caller')continue;
   const desc=Object.getOwnPropertyDescriptor(v,key);if(!('value'in desc))continue;
   const numeric=/^(0|[1-9][0-9]*)$/.test(key),keyId=numeric?ARRAY_BASE+Number(key):compiler.str(key);
   if(keyId>=(1<<20))throw Error('Property index overflow '+key);
   entries.push([BigInt(id)*(1n<<20n)+BigInt(keyId+1),value(desc.value)]);
  }
 }
 const encode=v=>typeof v==='string'?tagged(0xfffa,compiler.str(v)):v&&v.type==='undefined'?tagged(0xfffb):v&&v.type==='number'?value(Number(v.value)):value(v);
 const constants=program.constants.map(encode);
 fs.mkdirSync(folder,{recursive:true});
 const write=(name,values,Type)=>fs.writeFileSync(path.join(folder,name),Buffer.from(new Type(values).buffer));
 write('code.bin',program.code.flat(),Int32Array);write('functions.bin',program.functions.flatMap(f=>[f.start,f.registers,f.parameters]),Int32Array);
 write('headers.bin',[[0,0,0,0,0,0,0,0],...headers.slice(1)].flat(),Int32Array);
 write('keys.bin',entries.map(x=>x[0]),BigUint64Array);write('values.bin',entries.map(x=>x[1]),BigUint64Array);
 write('captures.bin',captures,BigUint64Array);write('constants.bin',constants,BigUint64Array);
 const metadata={version:1,globalId,rootId,outputId:ids.get(root.output),arrayPrototypeId:ids.get(Array.prototype),objects:objects.length,properties:entries.length,
  strings:compiler.strings,functions:program.functions,unsupported:program.errors,unknownNative:[...unknown.keys()],natives:NATIVES,
  sourceSha256:crypto.createHash('sha256').update(support.gpuBuild.analysis.functions.map(f=>f.source).join('\n')).digest('hex')};
 fs.writeFileSync(path.join(folder,'program.json'),JSON.stringify(metadata));
 console.log(JSON.stringify({folder,objects:objects.length,properties:entries.length,functions:program.functions.length,instructions:program.code.length,captures:captures.length,unknownNative:metadata.unknownNative,unsupported:metadata.unsupported},null,2));
 return metadata;
}
module.exports={exportGpu,NATIVES,ARRAY_BASE};
if(require.main===module)exportGpu(process.argv[2]||path.join(__dirname,'assets/gpu_program'),Number(process.argv[3]||18000));
