// Only this wrapper is ours. physics.js and rand.js remain byte-for-byte upstream.
import {PikaPhysics, PikaUserInput} from './assets/upstream/physics.js';
import {setCustomRng} from './assets/upstream/rand.js';
import readline from 'node:readline';
import {pathToFileURL} from 'node:url';

export const ACTIONS = [
  [0,0,0],[0,0,1],[0,-1,0],[1,0,0],[-1,0,0],[0,1,0],
  [1,-1,0],[-1,-1,0],[1,1,0],[-1,1,0],[0,-1,1],[1,0,1],
  [-1,0,1],[0,1,1],[1,-1,1],[-1,-1,1],[1,1,1],[-1,1,1],
];
let active = null;
setCustomRng(() => {
  let x = active.rng;
  x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
  active.rng = x >>> 0;
  return active.rng / 4294967296;
});

function playerValues(p, previous) {
  return [p.x,p.y,p.yVelocity,p.divingDirection,p.lyingDownDurationLeft,
    p.frameNumber,p.delayBeforeNextFrame,
    ...[0,1,2,3,4].map(s => +(p.state === s)), +previous];
}

function randomInt(row, n) {
  let x=row.rng; x^=x<<13; x^=x>>>17; x^=x<<5;
  row.rng=x>>>0;
  return Math.floor(row.rng/4294967296*n);
}

export function randomizeBallStart(row) {
  const ball=row.physics.ball;
  ball.x=20+randomInt(row,413);
  ball.previousX=ball.previousPreviousX=ball.x;
  ball.previousY=ball.previousPreviousY=ball.y;
}
export function observation(row, side) {
  const g = row.physics, b = g.ball;
  const p = [g.player1,g.player2];
  return [...playerValues(p[side],row.previous[side]),
    ...playerValues(p[1-side],row.previous[1-side]),
    b.x,b.y,b.previousX,b.previousY,b.previousPreviousX,b.previousPreviousY,
    b.xVelocity,b.yVelocity,+b.isPowerHit];
}

// Replies carry observations as base64 float64 instead of JSON number text:
// same values bit for bit, far less to format here and to parse in Python.
export function packObservations(rows) {
  const first = rows.find(row => row);
  const paired = Array.isArray(first[0]);
  const width = paired ? first[0].length : first.length;
  const shape = paired ? [rows.length, first.length, width] : [rows.length, width];
  const per = paired ? first.length*width : width;
  const out = new Float64Array(rows.length*per).fill(NaN);  // NaN marks a row never reset
  for (let i=0;i<rows.length;i++) {
    const row = rows[i];
    if (!row) continue;
    if (paired) for (let s=0;s<row.length;s++) out.set(row[s], i*per+s*width);
    else out.set(row, i*per);
  }
  return {f64: Buffer.from(out.buffer).toString('base64'), shape};
}
export function reply(result) {
  if (Array.isArray(result)) result = packObservations(result);
  else if (result && Array.isArray(result.observations))
    result = {...result, observations: packObservations(result.observations)};
  process.stdout.write(JSON.stringify({result})+'\n');
}

export class Simulator {
  constructor(count, options) {
    this.options = options;
    this.rows = Array.from({length:count}, () => null);
  }
  reset(indices, seeds, serves, jitter = false, randomBallX = false) {
    for (let k=0;k<indices.length;k++) {
      const i=indices[k];
      const row = {rng: (seeds[k] >>> 0) || 1, previous:[false,false], frames:0, ended:false};
      active = row;
      row.physics = new PikaPhysics(false,false);
      row.physics.ball.initializeForNewRound(serves[k] === 1);
      if (jitter) {
        // Training only. Preserve ordinary opening geometry for evaluation.
        row.physics.player1.x += randomInt(row,25);
        row.physics.player2.x -= randomInt(row,25);
        row.physics.ball.x += randomInt(row,17)-8;
      }
      if (randomBallX) {
        // Training-only drop, across the engine's actual asymmetric wall bounds.
        // Keep y=0, vx=0, vy=1 and the original player positions. Consistent
        // history avoids a fictitious pre-reset displacement in policy inputs.
        randomizeBallStart(row);
      }
      this.rows[i] = row;
    }
    return this.observe();
  }
  observe() {
    return this.rows.map(row => row ? [observation(row,0),observation(row,1)] : null);
  }
  step(actions) {
    if (actions.length !== this.rows.length) throw Error('Invalid batch length');
    const events=[];
    for(let i=0;i<this.rows.length;i++) {
      const row=this.rows[i];
      if(!row || row.ended) throw Error('Reset ended rows before stepping');
      active=row;
      const players=[row.physics.player1,row.physics.player2];
      const inputs=actions[i].map((a,side) => {
        if(!Number.isInteger(a) || a < -1 || a >= 18) throw Error('Invalid action');
        const input=new PikaUserInput();
        players[side].isComputer = a === -1;
        if(a !== -1) {
          const [x,y,held]=ACTIONS[a];
          input.xDirection=x; input.yDirection=y;
          input.powerHit=held && !row.previous[side] ? 1 : 0;
          row.previous[side]=!!held;
        }
        return input;
      });
      const landed=row.physics.runEngineForNextFrame(inputs);
      actions[i].forEach((a,s) => {if(a === -1) row.previous[s]=!!inputs[s].powerHit;});
      row.frames++;
      const timeout=!landed && row.frames >= this.options.max_rally_frames;
      row.ended=landed || timeout;
      events.push({landed,timeout,frames:row.frames,
        winner:landed ? +(row.physics.ball.punchEffectX < 216) : -1});
    }
    return {observations:this.observe(),events};
  }
}

async function main() {
 let simulator;
 const lines=readline.createInterface({input:process.stdin, crlfDelay:Infinity});
 for await (const line of lines) {
  try {
    const message=JSON.parse(line);
    let result;
    if(message.op === 'init') {simulator=new Simulator(message.count,message.options);result={ready:true};}
    else if(message.op === 'reset') result=simulator.reset(message.indices,message.seeds,message.serves,message.jitter,message.random_ball_x);
    else if(message.op === 'step') result=simulator.step(message.actions);
    else if(message.op === 'close') {process.stdout.write('{"ok":true}\n');break;}
    else throw Error('Unknown command');
    reply(result);
  } catch(error) {
    process.stdout.write(JSON.stringify({error:String(error.stack || error)})+'\n');
  }
 }
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
