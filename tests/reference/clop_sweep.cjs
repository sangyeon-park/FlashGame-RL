'use strict';
process.env.CLOP_SWEEP_OPT='2';process.env.CLOP_SWEEP_AUDIT='1';
const {ClopScene}=require('../../games/clop/direct_scene.cjs');
let count=0;
for(const dx of [0,-1000,-3000,-6000]){
 let scene=new ClopScene();if(dx)for(const b of scene.bodies)b.position.x+=dx;
 for(let i=0;i<128;i++){
  if(scene.ended){scene.dispose();scene=new ClopScene();}
  scene.step((i*13)%16);count++;
 }
 scene.dispose();
}
console.log('Original/optimized candidate order matched for '+count+' updates');
