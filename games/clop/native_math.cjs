'use strict';
const path=require('path');
let koffi;
for(const location of ['./assets/koffi','./assets/node_runtime/node_modules/koffi','../qwop/flash/assets/koffi']){
 try{koffi=require(location);break;}catch(error){if(error.code!=='MODULE_NOT_FOUND')throw error;}
}
if(!koffi)throw Error('Missing pinned Koffi: python -m games.clop.prepare_direct');
const lib=koffi.load(path.join(process.env.SystemRoot||'C:/Windows','System32','ucrtbase.dll'));
const math=Object.create(globalThis.Math);
// CLOP_MATH=web: Ruffle web (wasm Rust libm) instead of Ruffle desktop (Windows UCRT).
// CLOP physics calls only sin/cos/acos; any other transcendental would silently mix libms.
const mode=process.env.CLOP_MATH||'desktop';
if(mode!=='desktop'&&mode!=='web')throw Error('CLOP_MATH must be desktop or web');
const web=mode==='web'?require('./web_math.cjs'):null;
const unported=name=>()=>{throw Error('CLOP web math: '+name+' is not ported');};
for(const name of ['sin','cos','tan','asin','acos','atan','exp','log'])
 Object.defineProperty(math,name,{value:web?(web[name]||unported(name)):lib.func('double '+name+'(double x)')});
Object.defineProperty(math,'atan2',{value:web?unported('atan2'):lib.func('double atan2(double y, double x)')});
Object.defineProperty(math,'round',{value:x=>globalThis.Math.floor(x+.5)});
module.exports=math;
