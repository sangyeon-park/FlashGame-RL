import {PikaPhysics,PikaUserInput} from './physics.js';
import {LeftPolicy,ACTIONS,observation} from './policy.mjs';
const $=id=>document.getElementById(id);
const canvas=$('game'),ctx=canvas.getContext('2d');
ctx.scale(2,2);ctx.imageSmoothingEnabled=false;
let sheet,frames,policy,g,previous=[false,false],scores=[0,0],running=false,finished=false;
let totalFrames=0,rallyFrames=0,delay=0,nextServe=1,lastTime=0,accumulator=0;
const keys=new Set();
function sprite(name,x,y,flip=false,w=null,h=null) {
  const r=frames[name]?.frame;if(!r)return;
  ctx.save();ctx.translate(x,y);if(flip)ctx.scale(-1,1);
  ctx.drawImage(sheet,r.x,r.y,r.w,r.h,0,0,w??r.w,h??r.h);ctx.restore();
}
function centered(name,x,y,flip=false) {
  const r=frames[name]?.frame;if(!r)return;
  ctx.save();ctx.translate(x,y);if(flip)ctx.scale(-1,1);
  ctx.drawImage(sheet,r.x,r.y,r.w,r.h,-r.w/2,-r.h/2,r.w,r.h);ctx.restore();
}
function draw() {
  if(!frames||!g)return;
  ctx.fillStyle='#71b7ef';ctx.fillRect(0,0,432,304);
  sprite('objects/cloud.png',65,60);sprite('objects/cloud.png',294,84);
  sprite('objects/mountain.png',0,188);
  for(let x=0;x<432;x+=16) {
    sprite('objects/ground_red.png',x,248);
    sprite(`objects/ground_line${x===0?'_leftmost':x===416?'_rightmost':''}.png`,x,264);
    sprite('objects/ground_yellow.png',x,280);sprite('objects/ground_yellow.png',x,296);
  }
  sprite('objects/net_pillar_top.png',213,176);
  for(let y=184;y<280;y+=8)sprite('objects/net_pillar.png',213,y);
  for(const p of [g.player1,g.player2])centered('objects/shadow.png',p.x,273);
  centered('objects/shadow.png',g.ball.x,273);
  for(const [i,p] of [g.player1,g.player2].entries()) {
    const frame=p.state===4?0:Math.min(p.state===3?1:4,p.frameNumber);
    const flip=p.state===3||p.state===4?p.divingDirection===-1:i===1;
    centered(`pikachu/pikachu_${p.state}_${frame}.png`,p.x,p.y,flip);
  }
  const b=g.ball;
  if(b.isPowerHit) {
    ctx.globalAlpha=.35;centered('ball/ball_trail.png',b.previousPreviousX,b.previousPreviousY);
    ctx.globalAlpha=.6;centered('ball/ball_trail.png',b.previousX,b.previousY);ctx.globalAlpha=1;
  }
  centered(b.rotation===5?'ball/ball_hyper.png':`ball/ball_${b.rotation}.png`,b.x,b.y);
  ctx.fillStyle='#102d4d';ctx.font='bold 18px monospace';ctx.textAlign='center';
  ctx.fillText(String(scores[0]).padStart(2,'0'),39,29);ctx.fillText(String(scores[1]).padStart(2,'0'),393,29);
  $('leftScore').textContent=scores[0];$('rightScore').textContent=scores[1];
}
function banner(title,subtitle='') {
  $('message').replaceChildren(document.createTextNode(title));
  if(subtitle){const s=document.createElement('small');s.textContent=subtitle;$('message').append(s);}
  $('overlay').style.display='flex';
}
function newRally(serve) {
  g=new PikaPhysics(false,false);g.ball.initializeForNewRound(serve===1);
  previous=[false,false];rallyFrames=0;delay=0;
}
function reset() {
  running=false;finished=false;totalFrames=0;scores=[0,0];keys.clear();
  nextServe=Number($('serve').value);newRally(nextServe);$('start').textContent='시작';
  banner('준비되면 시작하세요','나는 오른쪽 · 첫 서브: '+(nextServe?'나':'모델'));
  $('status').textContent='준비 완료 · 15점 경기';draw();
}
function pause() {
  if(!running)return;running=false;keys.clear();$('start').textContent='계속';
  $('status').textContent=`일시정지 · 게임 시간 ${(totalFrames/25).toFixed(1)}초 · 랠리 ${(rallyFrames/25).toFixed(1)}초`;
  banner('일시정지','계속 버튼 또는 P 키로 재개');
}
function toggle() {
  if(!policy)return;if(running){pause();return;}
  if(finished)reset();running=true;lastTime=0;accumulator=0;keys.clear();
  $('overlay').style.display='none';$('start').textContent='일시정지';canvas.focus();
}
function tick() {
  if(delay){delay--;if(!delay)newRally(nextServe);return;}
  const a=policy.action(observation(g,previous)),[x,y,power]=ACTIONS[a];
  const left=new PikaUserInput();left.xDirection=x;left.yDirection=y;
  left.powerHit=+(power&&!previous[0]);previous[0]=!!power;
  const right=new PikaUserInput();
  right.xDirection=+keys.has('ArrowRight')-+keys.has('ArrowLeft');
  right.yDirection=keys.has('ArrowUp')?-1:keys.has('ArrowDown')?1:0;
  const held=keys.has('Enter')||keys.has('Space');right.powerHit=+(held&&!previous[1]);previous[1]=held;
  const landed=g.runEngineForNextFrame([left,right]);totalFrames++;rallyFrames++;
  if(landed) {
    const winner=+(g.ball.punchEffectX<216);scores[winner]++;nextServe=winner;
    if(scores[winner]>=15){finished=true;running=false;$('start').textContent='다시 시작';banner(winner?'내가 이겼습니다!':'모델 승리',`${scores[0]} : ${scores[1]} · 새 경기로 다시 도전하세요`);}
    else delay=25;
  }
  $('status').textContent=`${finished?'경기 종료':delay?(nextServe?'내 득점 · 내 서브':'모델 득점 · 모델 서브'):'플레이 중'} · 게임 시간 ${(totalFrames/25).toFixed(1)}초 · 랠리 ${(rallyFrames/25).toFixed(1)}초`;
}
function animate(now) {
  if(running) {
    if(!lastTime)lastTime=now;accumulator+=Math.min(now-lastTime,120);lastTime=now;
    while(accumulator>=40&&running){tick();accumulator-=40;}draw();
  }else lastTime=0;
  requestAnimationFrame(animate);
}
const controls=['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Enter','Space'];
addEventListener('keydown',e=>{
  if(e.target instanceof HTMLSelectElement)return;
  if(['KeyP','Escape'].includes(e.code)){e.preventDefault();if(!e.repeat){if(e.code==='Escape')pause();else toggle();}return;}
  if(controls.includes(e.code)){e.preventDefault();if(running)keys.add(e.code);}
});
addEventListener('keyup',e=>{keys.delete(e.code);if(controls.includes(e.code))e.preventDefault();});
addEventListener('blur',pause);document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});
$('start').onclick=toggle;$('reset').onclick=reset;$('serve').onchange=reset;
$('fullscreen').onclick=()=>document.querySelector('.screen').requestFullscreen();
document.querySelectorAll('[data-key]').forEach(b=>{
  b.onpointerdown=e=>{e.preventDefault();b.setPointerCapture(e.pointerId);if(running)keys.add(b.dataset.key);};
  b.onpointerup=b.onpointercancel=()=>keys.delete(b.dataset.key);
});
try {
  const [bundle,atlas]=await Promise.all([fetch('./model.json').then(r=>{if(!r.ok)throw Error('모델 파일');return r.json();}),fetch('./sprite_sheet.json').then(r=>r.json())]);
  sheet=new Image();sheet.src='./sprite_sheet.png';await sheet.decode();frames=atlas.frames;policy=new LeftPolicy(bundle);
  $('model').textContent=`Self-play · 최신 왼쪽 모델 · iteration ${bundle.iteration.toLocaleString()} · greedy 정책`;
  $('start').disabled=$('reset').disabled=false;reset();requestAnimationFrame(animate);
}catch(e){banner('불러오기 실패',String(e));$('status').textContent=String(e);console.error(e);}
