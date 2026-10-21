// Direct calls into the unmodified upstream engine versus our joint-step wrapper.
import assert from 'node:assert/strict';
import {Simulator,ACTIONS,observation} from '../../games/pikachu_volleyball/simulator.mjs';
import {PikaPhysics,PikaUserInput} from '../../games/pikachu_volleyball/assets/upstream/physics.js';
import {setCustomRng} from '../../games/pikachu_volleyball/assets/upstream/rand.js';

let frames=0, rallies=0;
for(let serve=0;serve<2;serve++) {
 for(let trial=0;trial<8;trial++) {
  setCustomRng(() => .375);
  const simulator = new Simulator(1,{max_rally_frames:1800});
  simulator.reset([0],[123],[serve],false);
  const reference = new PikaPhysics(false,false);
  reference.ball.initializeForNewRound(serve === 1);
  const previous=[false,false];
  for(let frame=0;frame<600;frame++) {
   const actions=[(frame*7+trial*3)%18,(frame*11+trial*5)%18];
   const inputs=actions.map((a,s) => {
    const [x,y,held]=ACTIONS[a], input=new PikaUserInput();
    input.xDirection=x;input.yDirection=y;input.powerHit=held && !previous[s] ? 1 : 0;
    previous[s]=!!held;
    return input;
   });
   const landed=reference.runEngineForNextFrame(inputs);
   const outcome=simulator.step([actions]);
   assert.equal(outcome.events[0].landed,landed);
   assert.deepEqual(simulator.rows[0].physics, reference);
   const row={physics:reference,previous};
   assert.deepEqual(outcome.observations[0],[observation(row,0),observation(row,1)]);
   frames++;
   if(landed) {rallies++;break;}
  }
 }
}
console.log(JSON.stringify({frames,rallies,parity:true}));
