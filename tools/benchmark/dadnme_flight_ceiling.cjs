'use strict';
const fs=require('fs');const {DadGame}=require('../../games/dadnme/env_core.cjs');
const out='measurements/dadnme_flight_20261101';const source=JSON.parse(fs.readFileSync('measurements/dadnme_clear_20261101/masks.json'));
const results=[];
for(const start of [3189,5302])for(const mode of ['earliest','alternate','hold']){
 const g=new DadGame({seed:10002});while(g.vm.getProp(g.vm.globals,'rlTick')<start){const t=g.vm.getProp(g.vm.globals,'rlTick')+1;g.frame(source[t]||0);}
 const rows=[];let impulses=[];let lastVy=null;const masks=source.slice(0,start+1);
 for(let i=0;i<1000;i++){
  const d=g.dude(),b=d.childByName('body'),vm=g.vm;
  if(d.currentFrame!==20)break;
  const vy=vm.getProp(b.obj,'speed_y'),by=vm.getProp(b.obj,'_y');
  const tick=vm.getProp(vm.globals,'rlTick');
  if(lastVy!==null&&vy<lastVy)impulses.push({tick,delta:vy-lastVy});
  rows.push({tick,bodyFrame:b.currentFrame,y:by,vy,x:g.num(d.obj,'x')});lastVy=vy;
  const s=mode==='earliest'?!g.flag(d.obj,'punched2'):mode==='alternate'?i%2===0:true;
  const mask=s?2:0;masks.push(mask);g.frame(mask);
 }
 const r={start,mode,frames:rows.length,seconds:rows.length/45,minY:Math.min(...rows.map(r=>r.y)),impulses,rows};results.push(r);
 fs.writeFileSync(out+`/ceiling_${start}_${mode}_masks.json`,JSON.stringify(masks));
}
fs.writeFileSync(out+'/ceiling.json',JSON.stringify(results,null,2));console.log(JSON.stringify(results.map(({rows,...r})=>r),null,2));
