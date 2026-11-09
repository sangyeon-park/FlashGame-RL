'use strict';
// Scripted reference player for 고기굽기: serve a piece whose faces are both done, turn a piece whose
// cooking face is done, otherwise bring the next reachable raw piece to its grill spot; a fraction
// `jitter` of the decisions is random (seeded).
const game = require('./game.cjs');
const { mulberry32 } = require('../ramen/bot.cjs');

function choose(env) {
  const [done] = game.FACE[game.round(env)];
  const pieces = Array.from({ length: game.SLOTS }, (_, s) => [s, game.piece(env, s)]).filter(([, p]) => p);
  for (const [s, p] of pieces) if (p.k === 1 && p.a >= done && p.b >= done) return 1 + game.SLOTS + s;
  for (const [s, p] of pieces) {
    if (p.k !== 1) continue;
    const cooking = p.aPlaying ? p.a : p.bPlaying ? p.b : 0;
    if (cooking >= done) return 1 + s;
  }
  for (const [s, p] of pieces) if (p.k !== 1 && game.pressPoint(env, p)) return 1 + s;
  return 0;
}

function playEpisode(env, { jitter = 0, botSeed = 1 } = {}) {
  const rng = mulberry32(botSeed);
  const actions = [];
  let ret = 0;
  while (!env.done) {
    const a = jitter && rng() < jitter ? Math.floor(rng() * game.actionNames.length) : choose(env);
    actions.push(a);
    ret += env.step(a).reward;
  }
  return { actions, ret, status: env.last };
}

module.exports = { choose, playEpisode };

if (require.main === module) {
  const { KFlashEnv } = require('../kflash/env_core.cjs');
  for (const seed of [1, 2, 3]) {
    const env = new KFlashEnv(game, { seed, maxSteps: 5000 });
    const t = Date.now();
    const r = playEpisode(env, {});
    console.log(`seed ${seed}: tot ${r.status.score} items ${r.status.items} success ${r.status.success} steps ${r.actions.length} ` +
      `frames ${env.frames} return ${r.ret.toFixed(2)} (${((env.frames / (Date.now() - t)) * 1000) | 0} fps)`);
  }
}
