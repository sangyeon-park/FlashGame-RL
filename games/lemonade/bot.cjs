'use strict';
// Scripted reference player for 레모네이드 팔기: press the button once the root timeline has stopped on a
// scene, otherwise wait (pressing the last button before its scene stops would restart the story).
// `spam` presses whenever a button is on screen; a fraction `jitter` of the decisions is random (seeded).
const game = require('./game.cjs');
const { mulberry32 } = require('../ramen/bot.cjs');

function choose(env, { spam = false } = {}) {
  if (!game.nextButton(env)) return 0;
  return spam || !env.root().playing ? 1 : 0;
}

function playEpisode(env, { jitter = 0, botSeed = 1, spam = false } = {}) {
  const rng = mulberry32(botSeed);
  const actions = [];
  let ret = 0;
  while (!env.done) {
    const a = jitter && rng() < jitter ? Math.floor(rng() * game.actionNames.length) : choose(env, { spam });
    actions.push(a);
    ret += env.step(a).reward;
  }
  return { actions, ret, status: env.last };
}

module.exports = { choose, playEpisode };

if (require.main === module) {
  const { KFlashEnv } = require('../kflash/env_core.cjs');
  for (const [name, opts] of [['bot', {}], ['spam', { spam: true }], ['random', { jitter: 1 }]]) {
    const env = new KFlashEnv(game, { seed: 1, maxSteps: 1000 });
    const t = Date.now();
    const r = playEpisode(env, opts);
    console.log(`${name}: score ${r.status.score} ended ${r.status.ended} steps ${r.actions.length} frames ${env.frames} ` +
      `return ${r.ret.toFixed(2)} truncated ${env.truncated} (${((env.frames / (Date.now() - t)) * 1000) | 0} fps)`);
  }
}
