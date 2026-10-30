'use strict';
const fs=require('fs'),vm=require('vm'),path=require('path');
const Math=require('./native_math.cjs');
const engine=path.join(__dirname,'assets/nape_fixed.cjs');
const box={module:{exports:{}},Math,console,Array,Date,Int32Array,Float64Array};
const floatBits=new ArrayBuffer(4),f32=new Float32Array(floatBits),i32=new Int32Array(floatBits);
box.clopInvSqrt=x=>{f32[0]=x;i32[0]=0x5f3759df-(i32[0]>>1);const y=f32[0];return y*(1.5-.5*x*y*y);};
box.$fieldDefaults=JSON.parse(fs.readFileSync(path.join(__dirname,'assets/nape_defaults.json'),'utf8'));
const defaultCode=`for(const [name,key,type,static_] of $fieldDefaults){
 let cls;try{cls=eval(name);}catch(e){continue;}if(!cls)continue;
 const object=static_?cls:cls.prototype;
 if(!Object.prototype.hasOwnProperty.call(object,key))object[key]=type==='int'||type==='uint'?0:type==='Boolean'?false:type==='Number'?NaN:null;
}`;
let engineCode=fs.readFileSync(engine,'utf8')
 .replace('Math.POSITIVE_INFINITY = Number.POSITIVE_INFINITY;','Math.POSITIVE_INFINITY = 1.79e308;')
 .replace('Math.NEGATIVE_INFINITY = Number.NEGATIVE_INFINITY;','Math.NEGATIVE_INFINITY = -1.79e308;')
 .replace('zpp_nape.callbacks.ZPP_CbType.ANY_SHAPE = new',defaultCode+'\nzpp_nape.callbacks.ZPP_CbType.ANY_SHAPE = new');
const layouts=new Map();
for(const [name,key,type,static_] of box.$fieldDefaults)if(!static_){
 const value=type==='int'||type==='uint'?'0':type==='Boolean'?'false':type==='Number'?'NaN':'null';
 if(!layouts.has(name))layouts.set(name,[]);layouts.get(name).push('if(!Object.hasOwn(this,"'+key+'"))this.'+key+'='+value+';');
}
for(const [name,fields] of layouts){
 const declaration=new RegExp('('+name.replaceAll('.','\\.')+' = function\\([^)]*\\) \\{)');
 engineCode=engineCode.replace(declaration,(_,start)=>start+fields.join(''));
}
// Keep Nape's namespace variables lexical. A separate VM global object turns
// hot broadphase property reads into cross-context lookups and is much slower.
let gpuBuild=null;
if(process.env.CLOP_GPU_EXPORT==='1'){
 const compiler=require('./gpu_compile.cjs');
 engineCode+='\n'+fs.readFileSync(path.join(__dirname,'gpu_driver.cjs'),'utf8');
 gpuBuild=compiler.instrument(engineCode);engineCode=gpuBuild.source;
 for(const f of gpuBuild.analysis.functions)if(f.node.type==='FunctionDeclaration'&&!f.parent)
  engineCode+='\n__gpuMark('+f.id+','+f.node.id.name+',()=>[]);';
}
const extra=gpuBuild?',gpuGlobals:{'+gpuBuild.globals.map(s=>JSON.stringify(s)+':'+s).join(',')+',Math,clopInvSqrt,Array,Object,Number,Boolean,String,parseInt,isNaN,isFinite,NaN,Infinity,undefined}':'';
const execute=vm.runInThisContext('(function(module,Math,clopInvSqrt,$fieldDefaults,__gpuMark){'+engineCode+'\nreturn {js,zpp_nape'+extra+'};})',{filename:engine});
const mark=(id,fn,captures)=>{Object.defineProperties(fn,{__gpuId:{value:id},__gpuCaptures:{value:captures}});return fn;};
const scopes=execute(box.module,Math,box.clopInvSqrt,box.$fieldDefaults,mark);
box.js=scopes.js;box.zpp_nape=scopes.zpp_nape;
if(!gpuBuild){const sweep=process.env.CLOP_SWEEP_OPT??'2';if(Number(sweep)>0)require('./sweep_fast.cjs').install(box.zpp_nape,Number(sweep));}
const instanceOf=box.js.Boot.__instanceof;
if(!gpuBuild)box.js.Boot.__instanceof=(value,type)=>type===Array?Array.isArray(value):instanceOf(value,type);
const nape=box.module.exports;
function properties(object){
 for(const key of Object.getOwnPropertyNames(object)) if(key.startsWith('get_')){
  const name=key.slice(4),setter=object['set_'+name];
  Object.defineProperty(object,name,{get:object[key],set:setter,configurable:true});
 }
}
for(const cls of Object.values(nape)) {properties(cls);properties(cls.prototype);}
class Sprite{}
class Dictionary{}
class FlxPoint {constructor(x=0,y=0){this.x=x;this.y=y;}}
class FlxSprite {
 constructor(x=0,y=0){this.x=x;this.y=y;this.width=this.height=1;this.exists=this.active=true;this.origin=new FlxPoint();}
 makeGraphic(w,h){this.width=w;this.height=h;return this;}
 loadGraphic(){return this;} addAnimation(){} play(){} update(){} destroy(){}
}
class FlxGroup {
 constructor(){this.members=[];}
 add(x){this.members.push(x);return x;}
 update(){for(const x of this.members)if(x.active!==false&&x.exists!==false&&x.update)x.update();}
}
class FlxSound {loadEmbedded(){return this;} play(){return this;} update(){} stop(){} destroy(){}}
const Assets=new Proxy({},{get:()=>null});
const FlxG={elapsed:.016,keys:{mask:0,previous:0,justPressed(k){let b=1<<'HJKL'.indexOf(k);return !!(this.mask&b)&&!(this.previous&b);},
 justReleased(k){let b=1<<'HJKL'.indexOf(k);return !(this.mask&b)&&!!(this.previous&b);}}};
for(let i=0;i<4;i++)Object.defineProperty(FlxG.keys,'HJKL'[i],{get(){return !!(this.mask&(1<<i));}});
module.exports={nape,internals:box.zpp_nape,Math,FlxGroup,FlxSprite,FlxPoint,FlxSound,FlxG,Assets,Sprite,Dictionary,gpuBuild,gpuGlobals:scopes.gpuGlobals};
