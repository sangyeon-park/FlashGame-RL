// Independent oracle: directly execute the unmodified pinned DuckLL engine.
import {MatchBatch} from '../../games/pikachu_volleyball/duckll_matches.mjs';
import {PROFILES} from '../../games/pikachu_volleyball/duckll_ui.mjs';
import {observation} from '../../games/pikachu_volleyball/simulator.mjs';
console.log=()=>{};
const fields=['isPlayer2','isComputer','divingDirection','lyingDownDurationLeft',
 'isWinner','gameEnded','computerWhereToStandBy','tactics','goodtime','attackX',
 'direction','fancy','secondattack','secondX','secondjump','juke','cooldown','frontfram',
 'x','y','yVelocity','isCollisionWithBallHappened','state','frameNumber',
 'normalStatusArmSwingDirection','delayBeforeNextFrame','computerBoldness'];
const ballfields=['x','y','xVelocity','yVelocity','expectedLandingPointX','rotation',
 'fineRotation','punchEffectX','punchEffectY','previousX','previousPreviousX',
 'previousY','previousPreviousY','punchEffectRadius','isPowerHit','frame','isPlayer2Serve'];
function number(v){return typeof v==='boolean'?+v:v??0;}
function state(r){
 let out=[];
 for(const p of [r.physics.player1,r.physics.player2]){
  out.push(...fields.map(k=>number(p[k])),...['isPlayer2','usingFullSkill','framesLeft','phase','action'].map(k=>number(p.serve[k])));
 }
 out.push(...ballfields.map(k=>number(r.physics.ball[k])));
 out.push(0,0,0,0,0); // Lazy path is recomputed before every AI frame.
 out.push(r.rng,r.aiRng,0,1,r.frames,+r.done,r.side,PROFILES.findIndex(p=>p.id===r.profile),...r.previous.map(Number));
 return out;
}
let rng=12345;function action(){rng=(Math.imul(rng,1664525)+1013904223)>>>0;return rng%18;}
const rows=[],starts=[];
for(let side=0;side<2;side++)for(let serve=0;serve<2;serve++)for(let level=0;level<13;level++){
 const seed=7301+level*31+side*1709+serve*3741;
 const batch=new MatchBatch({profile:PROFILES[level].id,winning_score:1,max_rally_frames:1800});
 batch.reset([seed],[side],[serve]);starts.push({seed,side,serve,level,state:state(batch.rows[0])});
 for(let frame=0;frame<300;frame++){
  let r=batch.rows[0];if(r.done)break;
  const before=state(r),a=action();batch.step([a]);r=batch.rows[0];
  rows.push({before,after:state(r),action:a,raw:observation(r,side),event:[+r.done,+r.timeout,r.frames,r.winner]});
 }
}
// Injected contact/airborne states exercise the expensive attack/defence branches.
// These are transition fixtures, not evidence of learned policy performance.
for(let side=0;side<2;side++)for(let level=0;level<13;level++)for(let c=0;c<48;c++){
 const batch=new MatchBatch({profile:PROFILES[level].id,winning_score:1,max_rally_frames:1800});
 batch.reset([17001+level*103+c*13+side],[side],[c%2]);const r=batch.rows[0];
 const p=side===1?r.physics.player1:r.physics.player2,other=side===1?r.physics.player2:r.physics.player1,b=r.physics.ball;
 p.tactics=0;p.state=c%3;p.yVelocity=c%17-8;p.y=p.state?110+c%130:244;
 p.x=p.isPlayer2?248+c*3%150:32+c*3%150;
 other.state=(c+1)%3;other.yVelocity=8-c%17;other.y=other.state?130+c%110:244;
 b.frame=20;b.x=c%3===0?216+(c%2?20:-20):p.x+(c%5-2)*12;
 b.y=p.y+(c%3-1)*20;b.xVelocity=c%21-10;b.yVelocity=c%31-15;b.isPowerHit=!!(c%2);
 for(let frame=0;frame<8;frame++){
  if(r.done)break;const before=state(r),a=action();batch.step([a]);
  rows.push({before,after:state(r),action:a,raw:observation(r,side),event:[+r.done,+r.timeout,r.frames,r.winner]});
 }
}
process.stdout.write(JSON.stringify({starts,rows}));
