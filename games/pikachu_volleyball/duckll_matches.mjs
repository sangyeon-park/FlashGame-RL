// Whole 15-point matches in independent worlds; upstream DuckLL files unmodified.
import {PikaPhysics,PikaUserInput} from './assets/duckll_upstream/physics.js';
import {setCustomRng} from './assets/duckll_upstream/rand.js';
import {configure} from './duckll_ui.mjs';
import {ACTIONS,observation} from './simulator.mjs';
import readline from 'node:readline';
import {pathToFileURL} from 'node:url';

let active;
function next(key) {
 let x=active[key];x^=x<<13;x^=x>>>17;x^=x<<5;
 active[key]=x>>>0;return active[key]/4294967296;
}
export function installRng() {
 setCustomRng(()=>next('rng'));
 // DuckLL intentionally keeps AI draws (true_rand and ServeMachine) separate
 // from seeded physical draws. Both streams are seeded here for reproducibility.
 Math.random=()=>next('aiRng');
}

export class MatchBatch {
 constructor(options) {
  configure(options.profiles ? options.profiles[0] : options.profile);
  this.options=options;
  this.rows=[];
  installRng();
 }
 reset(seeds,sides,serves) {
  if(this.options.profiles && this.options.profiles.length!==seeds.length)
   throw Error('Expected one DuckLL profile per world');
  this.rows=seeds.map((seed,i)=>{
   const row={rng:(seed>>>0)||1,aiRng:((seed^0x9e3779b9)>>>0)||1,
    side:sides[i],initialServe:serves[i],previous:[false,false],scores:[0,0],
    frames:0,rallyFrames:0,rallies:0,done:false,timeout:false,winner:-1,
    profile:this.options.profiles ? this.options.profiles[i] : this.options.profile};
   active=row;
   configure(row.profile);
   row.physics=new PikaPhysics(sides[i] !== 0,sides[i] !== 1);
   row.physics.ball.initializeForNewRound(serves[i]===1);
   return row;
  });
  return this.result();
 }
 prepareNextRally(index,winner) {
  const row=this.rows[index];
  active=row;
  configure(row.profile);
  const g=row.physics;
  g.player1.initializeForNewRound();g.player2.initializeForNewRound();
  g.ball.initializeForNewRound(winner===1);
  row.previous=[false,false];row.frames=0;row.rallyFrames=0;row.rallies=0;
  row.scores=[0,0];row.done=false;row.timeout=false;row.winner=-1;
 }
 step(actions) {
  if(actions.length!==this.rows.length) throw Error('Invalid action batch');
  for(let i=0;i<this.rows.length;i++) {
   const row=this.rows[i];
   if(row.done) continue;
   active=row;
   configure(row.profile);
   const action=actions[i];
   if(!Number.isInteger(action)||action<0||action>=18)throw Error('Invalid action');
   const inputs=[new PikaUserInput(),new PikaUserInput()];
   const [x,y,held]=ACTIONS[action],input=inputs[row.side];
   input.xDirection=x;input.yDirection=y;input.powerHit=held&&!row.previous[row.side]?1:0;
   row.previous[row.side]=!!held;
   const landed=row.physics.runEngineForNextFrame(inputs);
   row.previous[1-row.side]=!!inputs[1-row.side].powerHit;
   row.frames++;row.rallyFrames++;
   if(landed) {
    const winner=+(row.physics.ball.punchEffectX<216);
    row.scores[winner]++;row.rallies++;
    if(row.scores[winner]>=this.options.winning_score) {
     row.done=true;row.winner=winner;
    } else {
     const g=row.physics;
     // Match original gameplay: point winner serves; preserve RNG and AI
     // instance across rallies, resetting through upstream initialization.
     g.player1.initializeForNewRound();g.player2.initializeForNewRound();
     g.ball.initializeForNewRound(winner===1);
     row.previous=[false,false];row.rallyFrames=0;
    }
   } else if(row.rallyFrames>=this.options.max_rally_frames) {
    row.done=true;row.timeout=true;
    // An unresolved rally does not fabricate a point or match victory.
   }
  }
  return this.result();
 }
 result() {
  return {observations:this.rows.map(r=>observation(r,r.side)),
   matches:this.rows.map(r=>({side:r.side,initial_serve:r.initialServe,scores:r.scores,
    frames:r.frames,rallies:r.rallies,done:r.done,timeout:r.timeout,winner:r.winner}))};
 }
}

async function main() {
 console.log=()=>{}; // Upstream debug logging must not contaminate JSON protocol.
 let batch;
 const lines=readline.createInterface({input:process.stdin,crlfDelay:Infinity});
 for await(const line of lines) {
  try {
   const m=JSON.parse(line);let result;
   if(m.op==='init'){batch=new MatchBatch(m.options);result={ready:true};}
   else if(m.op==='reset')result=batch.reset(m.seeds,m.sides,m.serves);
   else if(m.op==='step')result=batch.step(m.actions);
   else throw Error('Unknown DuckLL match command');
   process.stdout.write(JSON.stringify({result})+'\n');
  }catch(error){process.stdout.write(JSON.stringify({error:String(error.stack||error)})+'\n');}
 }
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)await main();
