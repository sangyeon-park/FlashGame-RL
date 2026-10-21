// The Windows Ruffle build calls the Universal CRT for transcendental functions.
// V8's approximations can differ by one ulp and change long contact trajectories.
'use strict';
const path=require('path');
const koffi=require('./assets/koffi');
const lib=koffi.load(path.join(process.env.SystemRoot||'C:/Windows','System32','ucrtbase.dll'));
const math=Object.create(globalThis.Math);
for(const name of ['sin','cos','tan','asin','acos','atan','exp','log'])
 Object.defineProperty(math,name,{value:lib.func('double '+name+'(double x)')});
Object.defineProperty(math,'atan2',{value:lib.func('double atan2(double y, double x)')});
// AVM2 Math.round is floor(x + .5), including a positive zero result.
Object.defineProperty(math,'round',{value:x=>globalThis.Math.floor(x+.5)});
module.exports=math;
