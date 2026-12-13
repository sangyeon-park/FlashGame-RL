// Original-serve training with small bounded position jitter; upstream unchanged.
import {MatchBatch} from './duckll_matches.mjs';
import {reply} from './simulator.mjs';
import readline from 'node:readline';

console.log=()=>{};
let batch;
function integer(row,low,high) {
 let x=row.rng;x^=x<<13;x^=x>>>17;x^=x<<5;row.rng=x>>>0;
 return low+Math.floor(row.rng/4294967296*(high-low+1));
}
function jitter(row,options) {
 const ball=row.physics.ball, radius=options.ball_jitter;
 ball.x=integer(row,Math.max(20,ball.x-radius),Math.min(432,ball.x+radius));
 ball.previousX=ball.previousPreviousX=ball.x;
 ball.previousY=ball.previousPreviousY=ball.y;
 for(const player of [row.physics.player1,row.physics.player2]) {
  player.x=integer(row,Math.max(32,player.x-options.player_jitter),
   Math.min(400,player.x+options.player_jitter));
 }
}
for await(const line of readline.createInterface({input:process.stdin,crlfDelay:Infinity})) {
 try {
  const m=JSON.parse(line);let result;
  if(m.op==='init') {
   batch=new MatchBatch({...m.options,profile:'L0',winning_score:1});
   batch.rows=new Array(m.count);result={ready:true};
  } else if(m.op==='reset') {
   for(let j=0;j<m.indices.length;j++) {
    const single=new MatchBatch({...batch.options,profile:m.profiles[j]});
    single.reset([m.seeds[j]],[m.sides[j]],[m.serves[j]]);
    jitter(single.rows[0],batch.options);
    batch.rows[m.indices[j]]=single.rows[0];
   }
   result=batch.result();
  } else if(m.op==='step')result=batch.step(m.actions);
  else throw Error('Unsupported mastery rally operation');
  reply(result);
 } catch(error) {
  process.stdout.write(JSON.stringify({error:String(error.stack||error)})+'\n');
 }
}
