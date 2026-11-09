'use strict';
// Scripted reference player for 죽림고수: step away from the arrows that will be close in a few frames
// (inverse-square repulsion from their extrapolated positions) with a weak pull to the centre; a
// fraction `jitter` of the decisions is random (seeded).
const game = require('./game.cjs');
const { mulberry32 } = require('../ramen/bot.cjs');

const A = Object.fromEntries(game.actionNames.map((n, i) => [n, i]));

function choose(env, { lookahead = 4, reach = 70, centre = 0.0006 } = {}) {
  const pd = game.playerClip(env);
  if (!pd) return A.none;
  const vm = env.player.vm;
  const pos = vm.peekProp(pd.obj, 'pos');
  const px = vm.peekProp(pos, 'x'), py = vm.peekProp(pos, 'y');
  let fx = -px * centre, fy = -py * centre;
  for (const a of game.arrows(env, pd)) {
    const ax = a.x + lookahead * a.vx, ay = a.y + lookahead * a.vy;
    const dx = px - ax, dy = py - ay, d2 = dx * dx + dy * dy;
    if (d2 < reach * reach && d2 > 0) { fx += dx / d2; fy += dy / d2; }
  }
  const t = 0.002;
  const h = fx < -t ? 'left' : fx > t ? 'right' : '';
  const v = fy < -t ? 'up' : fy > t ? 'down' : '';
  return A[v && h ? `${v}_${h}` : v || h || 'none'];
}

function playEpisode(env, { jitter = 0, botSeed = 1, ...opts } = {}) {
  const rng = mulberry32(botSeed);
  const actions = [];
  let ret = 0;
  while (!env.done) {
    const a = jitter && rng() < jitter ? Math.floor(rng() * game.actionNames.length) : choose(env, opts);
    actions.push(a);
    ret += env.step(a).reward;
  }
  return { actions, ret, status: env.last, frames: env.frames };
}

module.exports = { playEpisode, choose, A };

if (require.main === module) {
  const { KFlashEnv } = require('../kflash/env_core.cjs');
  const env = new KFlashEnv(game, { seed: Number(process.argv[4] || 1), logEvents: true, maxSteps: 20000 });
  const t0 = Date.now();
  const r = playEpisode(env, { jitter: Number(process.argv[2] || 0), botSeed: Number(process.argv[3] || 1) });
  console.log(JSON.stringify({ steps: r.actions.length, return: +r.ret.toFixed(3), ...r.status, frames: r.frames, playFrames: env.playFrames, ms: Date.now() - t0 }));
}
