// Training rallies use the same pinned engine and bot configuration as evaluation.
import {MatchBatch} from './duckll_matches.mjs';
import {randomizeBallStart} from './simulator.mjs';
import readline from 'node:readline';

console.log=()=>{};
let batch;
for await(const line of readline.createInterface({input:process.stdin,crlfDelay:Infinity})) {
 try {
  const m=JSON.parse(line);let result;
  if(m.op==='init') {
   batch=new MatchBatch({...m.options,profile:'L0',winning_score:1});
   batch.rows=new Array(m.count);
   result={ready:true};
  } else if(m.op==='reset') {
   for(let j=0;j<m.indices.length;j++) {
    const single=new MatchBatch({...batch.options,profile:m.profiles[j]});
    single.reset([m.seeds[j]],[m.sides[j]],[m.serves[j]]);
    if(m.random_ball_x)randomizeBallStart(single.rows[0]);
    batch.rows[m.indices[j]]=single.rows[0];
   }
   result=batch.result();
  } else if(m.op==='continue') {
   for(const i of m.indices) {
    const row=batch.rows[i];
    if(!row.done || row.timeout || row.winner<0)
     throw Error('Only a completed scored rally can continue');
    // Reuse the exact full-match new-round path, including the existing players,
    // bot memory and RNG streams. A PPO episode still ends at each point.
    const winner=row.winner;
    // MatchBatch owns the active RNG row; select it without advancing physics.
    batch.prepareNextRally(i,winner);
    if(m.random_ball_x)randomizeBallStart(row);
   }
   result=batch.result();
  } else if(m.op==='step') result=batch.step(m.actions);
  else throw Error('Unknown DuckLL rally command');
  process.stdout.write(JSON.stringify({result})+'\n');
 } catch(error) {
  process.stdout.write(JSON.stringify({error:String(error.stack||error)})+'\n');
 }
}
