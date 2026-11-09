'use strict';
const fs=require('fs'),path=require('path');
const {DadGame}=require('../../games/dadnme/env_core.cjs');
const output=process.argv[2]||'measurements/dadnme_flight_20261101';fs.mkdirSync(output,{recursive:true});
const masks=JSON.parse(fs.readFileSync('measurements/dadnme_clear_20261101/masks.json'));
const g=new DadGame({seed:10002});
function row(mask){const d=g.dude(),go=g.game();if(!d)return null;const b=d.childByName('body'),o=d.obj,vm=g.vm;
 const n=(ob,key)=>{const v=vm.getProp(ob,key);return typeof v==='number'?v:null;};
 return {tick:n(vm.globals,'rlTick'),mask,frame:d.currentFrame,bframe:b?.currentFrame,x:n(o,'x'),y:n(o,'y'),
  by:b?n(b.obj,'_y'):null,bx:b?n(b.obj,'_x'):null,vx:b?n(b.obj,'speed_x'):null,vy:b?n(b.obj,'speed_y'):null,
  group:n(o,'punch_group'),num:n(o,'punch_num'),punching:vm.getProp(o,'punching'),s_latch:vm.getProp(o,'punched2'),
  face:d.scaleX(),bounds:vm.getProp(o,'bounds'),hitwall:vm.getProp(o,'hitwall'),
  collision:g.obj(o,'collide')?vm.toStr(vm.getProp(g.obj(o,'collide'),'_name')):null,
  checkpoint:go?n(go.obj,'checkpoint'):null,right:go?n(g.obj(go.obj,'limit_bottomright'),'x'):null,
  left:go?n(g.obj(go.obj,'limit_topleft'),'x'):null,gx:go?n(go.obj,'game_x'):null};}
const rows=[];
for(let i=0;i<masks.length+1;i++){const tick=g.vm.getProp(g.vm.globals,'rlTick')+1;if(tick>=masks.length)break;const m=masks[tick]||0;g.frame(m);const r=row(m);if(r)rows.push(r);}
const segments=[];let segment=null;
for(const r of rows){if(r.frame===20){if(!segment)segment={start:r.tick,rows:[]};segment.rows.push(r);}else if(segment){segments.push(segment);segment=null;}}
if(segment)segments.push(segment);
const summary=segments.map(s=>{const a=s.rows,b=a[0],e=a[a.length-1],press=a.filter((r,i)=>r.mask&2 && !(i?a[i-1].mask&2:0));
 let stationary=0,vertical=[];for(let i=1;i<a.length;i++)if(Math.abs(a[i].x-a[i-1].x)<.001 && a[i].by<a[i-1].by)vertical.push(a[i].tick);
 return {start:b.tick,end:e.tick,frames:a.length,seconds:a.length/45,minBodyY:Math.min(...a.map(r=>r.by)),x0:b.x,x1:e.x,
 checkpoint:b.checkpoint,sPressTicks:press.map(r=>r.tick),verticalFrames:vertical.length,firstVertical:vertical[0]};});
fs.writeFileSync(path.join(output,'policy_frames.json'),JSON.stringify(rows));fs.writeFileSync(path.join(output,'segments.json'),JSON.stringify(summary,null,2));
console.log(JSON.stringify(summary.sort((a,b)=>b.frames-a.frames).slice(0,10),null,2));
