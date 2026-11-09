'use strict';
// Scripted reference player for 눈빛보내기: walk over dropped hearts, beam the nearest boy in reach,
// answer a rival's beam by clicking fast, otherwise walk the corridor and sometimes take the stairs;
// a fraction `jitter` of the decisions is random (seeded).
const game = require('./game.cjs');
const { mulberry32 } = require('../ramen/bot.cjs');

const A = Object.fromEntries(game.actionNames.map((n, i) => [n, i]));

function choose(env, rng, state) {
  const v = n => env.player.vm.toBool(env.value([n]));
  if (v('renda')) return A.click_fast;
  const h = env.clip('heroine_mc');
  const hx = h ? h.matrix.tx / 20 : 300;
  const heart = game.hearts(env)[0];
  if (heart && heart.x > -20 && heart.x < 620) {   // walk over a dropped heart
    const dx = heart.x - hx;
    if (Math.abs(dx) > 150) return dx > 0 ? A.point_300 : A['point_-300'];
    return dx > 0 ? A.point_100 : A['point_-100'];
  }
  const bs = game.boys(env);
  const target = bs.find(b => env.player.vm.toBool(env.player.vm.getProp(b.clip.obj, 'contact'))
    && !env.player.vm.toBool(env.player.vm.getProp(b.clip.obj, 'man_down')));
  if (target && bs.indexOf(target) < 3) return A['beam_boy' + (bs.indexOf(target) + 1)];
  if (game.buttonPoint(env, 'up_btn_mc') && rng() < 0.5) return A.stairs_up;
  if (game.buttonPoint(env, 'down_btn_mc') && rng() < 0.3) return A.stairs_down;
  if (v('limitRight')) state.dir = -1;
  if (v('limitLeft')) state.dir = 1;
  return state.dir > 0 ? A.point_100 : A['point_-100'];
}

function playEpisode(env, { jitter = 0, botSeed = 1 } = {}) {
  const rng = mulberry32(botSeed);
  const state = { dir: 1 };
  const actions = [];
  let ret = 0;
  while (!env.done) {
    const a = jitter && rng() < jitter ? Math.floor(rng() * game.actionNames.length) : choose(env, rng, state);
    actions.push(a);
    ret += env.step(a).reward;
  }
  return { actions, ret, status: env.last, frames: env.frames };
}

module.exports = { playEpisode, A };

if (require.main === module) {
  const { KFlashEnv } = require('../kflash/env_core.cjs');
  const env = new KFlashEnv(game, { seed: Number(process.argv[4] || 1), logEvents: true, maxSteps: 3000 });
  const t0 = Date.now();
  const r = playEpisode(env, { jitter: Number(process.argv[2] || 0), botSeed: Number(process.argv[3] || 1) });
  console.log(JSON.stringify({ steps: r.actions.length, return: r.ret, ...r.status, frames: r.frames, root: env.root().currentFrame,
    sync: env.syncFrame, ms: Date.now() - t0 }));
}
