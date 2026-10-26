// The left-court policy uses the same 35 raw features and fixed scaling as training.
export const ACTIONS = [
  [0,0,0],[0,0,1],[0,-1,0],[1,0,0],[-1,0,0],[0,1,0],
  [1,-1,0],[-1,-1,0],[1,1,0],[-1,1,0],[0,-1,1],[1,0,1],
  [-1,0,1],[0,1,1],[1,-1,1],[-1,-1,1],[1,1,1],[-1,1,1],
];
const low = [32,108,-16,-1,-2,0,0,0,0,0,0,0,0];
const high = [400,244,16,1,3,4,5,1,1,1,1,1,1];
const LOW = [...low,...low,20,0,0,0,0,0,-20,-256,0];
const HIGH = [...high,...high,432,252,432,252,432,252,20,256,1];
const f = Math.fround;
export function normalize(raw) {
  return Float32Array.from(raw, (x,i) => f(f(f(2*f(x-LOW[i]))/f(HIGH[i]-LOW[i]))-1));
}
function player(p, previous) {
  return [p.x,p.y,p.yVelocity,p.divingDirection,p.lyingDownDurationLeft,
    p.frameNumber,p.delayBeforeNextFrame,...[0,1,2,3,4].map(s=>+(p.state===s)),+previous];
}
export function observation(g, previous) {
  const b=g.ball;
  return [...player(g.player1,previous[0]),...player(g.player2,previous[1]),
    b.x,b.y,b.previousX,b.previousY,b.previousPreviousX,b.previousPreviousY,
    b.xVelocity,b.yVelocity,+b.isPowerHit];
}
function dense(input, weights, bias, relu) {
  const out=new Float32Array(bias.length);
  for(let j=0;j<out.length;j++) {
    let v=bias[j]; const row=weights[j];
    for(let i=0;i<input.length;i++) v+=row[i]*input[i];
    out[j]=relu?Math.max(0,v):v;
  }
  return out;
}
export class LeftPolicy {
  constructor(bundle) { this.bundle=bundle; this.w=bundle.weights; }
  logits(raw) {
    const w=this.w;
    const h1=dense(normalize(raw),w['linear.1.weight'],w['linear.1.bias'],true);
    const h2=dense(h1,w['linear.4.weight'],w['linear.4.bias'],true);
    return dense(h2,w['final.weight'],w['final.bias'],false);
  }
  action(raw) {
    const logits=this.logits(raw);let best=0;
    for(let i=1;i<logits.length;i++) if(logits[i]>logits[best])best=i;
    return best;
  }
}
