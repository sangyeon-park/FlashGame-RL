'use strict';
// Run the current official HTML5 code through the existing display-only adapter.
const fs=require('fs');
const E=require(process.argv[2]);
const cases=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
const slots={leftFoot:3,torso:5,head:10,rightFoot:11};
function sample(g,f){
 const bodies={};
 for(const name of Object.keys(slots)){
  const b=g[name]._components.get('physicsBody').body,p=b.getPosition(),v=b.getLinearVelocity();
  bodies[name]={x:p.x*40,y:p.y*40,angle_degrees:b.getAngle()*180/Math.PI,velocity_x:v.x,velocity_y:v.y};
 }
 return {frame:f,bodies,score:g.score,sim_time:g.scoreTime,failed:!!g.fallen,finished:!!g.gameEnded};
}
const results={};
for(const [name,actions] of Object.entries(cases)){
 const g=E.createGame(),frames=[sample(g,0)];
 let failedAt=null;
 for(let i=0;i<actions.length;i++){
  for(let bit=0;bit<4;bit++)(actions[i]&(1<<bit))?g.oninputdown('QWOP'[bit]):g.oninputup('QWOP'[bit]);
  g.update(1/30);frames.push(sample(g,i+1));
  if(g.fallen){failedAt=i+1;break;}
 }
 results[name]={failed_at:failedAt,frames};
}
process.stdout.write(JSON.stringify(results));
