'use strict';
// Scripted reference player for 고향만두: the right filling, flour 2 + water 1, a shape and a cooking
// method (default long half moon + bake), optionally with a fraction of random decisions.
const game = require('./game.cjs');
const { mulberry32 } = require('../ramen/bot.cjs');

const A = Object.fromEntries(game.actionNames.map((n, i) => [n, i]));
// Filling buttons by position: top row pork, tofu, onion, cabbage, egg, sesame oil, ace;
// bottom row pepper, garlic, cheese, green onion, jang, mayo, ong.
const RIGHT_FILLING = [A.top_1, A.top_2, A.top_3, A.top_4, A.top_6, A.bottom_2, A.bottom_4];
const SHAPES = { long: A.bottom_2, ttoari: A.bottom_4, squash: A.bottom_6 };
const COOK = { boil: A.bottom_2, bake: A.bottom_4, steam: A.bottom_6 };

// [screen root frame, clicks] per phase; the bot waits for each screen's transition to finish.
function plan({ shape = 'long', cook = 'bake', flour = A.bottom_2, water = A.bottom_5 } = {}) {
  return [[92, [...RIGHT_FILLING, A.next]], [106, [flour, water, A.next]], [124, [SHAPES[shape], A.next]],
    [130, [COOK[cook]]], [131, [A.next]]];
}

function playEpisode(env, { jitter = 0, botSeed = 1, ...opts } = {}) {
  const rng = mulberry32(botSeed);
  const phases = plan(opts);
  const actions = [];
  let ret = 0, phase = 0, k = 0;
  while (!env.done) {
    let a = A.wait;
    if (jitter && rng() < jitter) a = Math.floor(rng() * game.actionNames.length);
    else if (phase < phases.length && env.root().currentFrame === phases[phase][0]) {
      a = phases[phase][1][k++];
      if (k === phases[phase][1].length) { phase++; k = 0; }
    }
    actions.push(a);
    ret += env.step(a).reward;
  }
  return { actions, ret, status: env.last, frames: env.frames };
}

module.exports = { plan, playEpisode, A, SHAPES, COOK };

if (require.main === module) {
  const { KFlashEnv } = require('../kflash/env_core.cjs');
  const env = new KFlashEnv(game, { logEvents: true, maxSteps: 200 });
  const r = playEpisode(env, { jitter: Number(process.argv[2] || 0), botSeed: Number(process.argv[3] || 1) });
  console.log(JSON.stringify({ steps: r.actions.length, return: r.ret, ...r.status, frames: r.frames, root: env.root().currentFrame, marks: game.marks(env) }));
}
