'use strict';
const path=require('path');
let koffi;
for(const location of ['./assets/koffi','./assets/node_runtime/node_modules/koffi','../qwop_flash/assets/koffi']){
 try{koffi=require(location);break;}catch(error){if(error.code!=='MODULE_NOT_FOUND')throw error;}
}
if(!koffi)throw Error('Missing pinned Koffi: python -m games.clop.prepare_direct');
const lib=koffi.load(path.join(process.env.SystemRoot||'C:/Windows','System32','ucrtbase.dll'));
const math=Object.create(globalThis.Math);
for(const name of ['sin','cos','tan','asin','acos','atan','exp','log'])
 Object.defineProperty(math,name,{value:lib.func('double '+name+'(double x)')});
Object.defineProperty(math,'atan2',{value:lib.func('double atan2(double y, double x)')});
Object.defineProperty(math,'round',{value:x=>globalThis.Math.floor(x+.5)});
module.exports=math;
