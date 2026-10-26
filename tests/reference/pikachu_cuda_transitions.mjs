// Independent transition fixtures from the unmodified, hash-pinned JS engine.
import {Simulator} from '../../games/pikachu_volleyball/simulator.mjs';

function packed(row) {
  const values=[];
  for(const p of [row.physics.player1,row.physics.player2]) {
    values.push(p.x,p.y,p.yVelocity,p.divingDirection,p.lyingDownDurationLeft,
      p.state,p.frameNumber,p.normalStatusArmSwingDirection,p.delayBeforeNextFrame,
      +p.isCollisionWithBallHappened,p.computerBoldness,p.computerWhereToStandBy);
  }
  const b=row.physics.ball;
  values.push(b.x,b.y,b.xVelocity,b.yVelocity,b.previousX,b.previousY,
    b.previousPreviousX,b.previousPreviousY,+b.isPowerHit,b.expectedLandingPointX,
    b.rotation,b.fineRotation,b.punchEffectX,b.punchEffectY,b.punchEffectRadius,
    row.rng|0,1,...row.previous.map(Number),row.frames,+row.ended,1,0,-1);
  return values;
}

let rng=17023;
function action() {rng^=rng<<13;rng^=rng>>>17;rng^=rng<<5;return (rng>>>0)%18;}
const transitions=[],starts=[];
// Boundary cases complement naturally occurring trajectories: exact net edges,
// asymmetric walls, latched collisions, landing, key edges, diving/recovery.
for(let trial=0;trial<40;trial++) {
  const sim=new Simulator(1,{max_rally_frames:300});
  sim.reset([0],[1001+trial],[trial%2],false);
  const row=sim.rows[0],b=row.physics.ball,p=row.physics.player1;
  const cases=[
    {x:20,y:40,xVelocity:-20,yVelocity:-4},
    {x:432,y:40,xVelocity:20,yVelocity:4},
    {x:216,y:176,xVelocity:0,yVelocity:5},
    {x:215,y:192,xVelocity:10,yVelocity:5},
    {x:217,y:193,xVelocity:-10,yVelocity:5},
    {x:36,y:220,xVelocity:0,yVelocity:0},
    {x:36,y:251,xVelocity:0,yVelocity:2},
    {x:396,y:251,xVelocity:0,yVelocity:2},
    {x:36,y:210,xVelocity:0,yVelocity:-2},
    {x:36,y:210,xVelocity:0,yVelocity:1},
  ];
  Object.assign(b,cases[trial%cases.length]);
  if(trial>=10&&trial<20)p.state=2;
  if(trial>=20&&trial<30) {p.state=4;p.lyingDownDurationLeft=trial%5-2;}
  if(trial>=30) {p.isCollisionWithBallHappened=true;row.previous[0]=true;}
  const actions=[trial%3===0?-1:17,trial%4===0?-1:14];
  const before=packed(row),out=sim.step([actions]),e=out.events[0];
  transitions.push({before,actions,after:packed(row),raw:out.observations[0],
    event:[+e.landed,+e.timeout,e.frames,e.winner]});
}
for(let trial=0;trial<64;trial++) {
  const seed=(trial*101+123)>>>0,serve=trial%2,jitter=trial%3===0,randomBall=trial%4===0;
  const sim=new Simulator(1,{max_rally_frames:300});
  const raw=sim.reset([0],[seed],[serve],jitter,randomBall);
  starts.push({seed,serve,jitter,randomBall,state:packed(sim.rows[0]),raw:raw[0]});
  for(let frame=0;frame<300;frame++) {
    const mode=trial%4;
    const actions=[mode===1||mode===3?-1:action(),mode===2||mode===3?-1:action()];
    const before=packed(sim.rows[0]);
    const out=sim.step([actions]);
    const event=out.events[0];
    transitions.push({before,actions,after:packed(sim.rows[0]),raw:out.observations[0],
      event:[+event.landed,+event.timeout,event.frames,event.winner]});
    if(event.landed||event.timeout)break;
  }
}
console.log(JSON.stringify({starts,transitions}));
