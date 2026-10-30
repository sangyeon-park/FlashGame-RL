'use strict';
const fs=require('fs');const {ClopScene}=require('../direct_scene.cjs');
const s=new ClopScene(),values=[];
function emit(){for(const b of s.bodies)values.push(b.position.x,b.position.y,b.rotation,b.velocity.x,b.velocity.y,b.angularVel);values.push(s.score,s.ended?1:0);}
emit();for(let i=0;i<96;i++){if(!s.ended)s.step((i*13)%16);emit();}s.dispose();
fs.writeFileSync(process.argv[2],Buffer.from(new Float64Array(values).buffer));
