// DuckLL's human-controlled physics versus the pinned original physics.
import assert from 'node:assert/strict';
import {PikaPhysics as Original,PikaUserInput} from '../../games/pikachu_volleyball/assets/upstream/physics.js';
import {setCustomRng as originalRng} from '../../games/pikachu_volleyball/assets/upstream/rand.js';
import {PikaPhysics as DuckLL} from '../../games/pikachu_volleyball/assets/duckll_upstream/physics.js';
import {setCustomRng as duckRng} from '../../games/pikachu_volleyball/assets/duckll_upstream/rand.js';
import {ACTIONS} from '../../games/pikachu_volleyball/simulator.mjs';
const playerKeys=['x','y','yVelocity','divingDirection','lyingDownDurationLeft','state',
 'frameNumber','delayBeforeNextFrame','isCollisionWithBallHappened'];
const ballKeys=['x','y','xVelocity','yVelocity','previousX','previousY',
 'previousPreviousX','previousPreviousY','isPowerHit'];
function state(g) {
 return [playerKeys.map(k=>g.player1[k]),playerKeys.map(k=>g.player2[k]),ballKeys.map(k=>g.ball[k])];
}
console.log=()=>{};
Math.random=()=>.375;
originalRng(()=>.375);duckRng(()=>.375);
let frames=0,rallies=0;
for(let serve=0;serve<2;serve++)for(let trial=0;trial<8;trial++) {
 const original=new Original(false,false),duck=new DuckLL(false,false);
 original.ball.initializeForNewRound(serve===1);duck.ball.initializeForNewRound(serve===1);
 const previous=[false,false];
 for(let frame=0;frame<600;frame++) {
  const actions=[(frame*7+trial*3)%18,(frame*11+trial*5)%18];
  const input=actions.map((a,s)=>{
   const [x,y,held]=ACTIONS[a],key=new PikaUserInput();
   key.xDirection=x;key.yDirection=y;key.powerHit=held&&!previous[s]?1:0;
   previous[s]=!!held;return key;
  });
  const landed=original.runEngineForNextFrame(input.map(k=>({...k})));
  assert.equal(duck.runEngineForNextFrame(input.map(k=>({...k}))),landed);
  assert.deepEqual(state(duck),state(original));frames++;
  if(landed){rallies++;break;}
 }
}
process.stdout.write(JSON.stringify({parity:true,frames,rallies})+'\n');
