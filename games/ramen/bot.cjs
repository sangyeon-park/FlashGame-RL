'use strict';
// Scripted reference player for 슈의 라면가게 (tests, Ruffle parity episodes, baselines).
// Per pot: water, noodles, soup; after the boil, egg and green onion; serve while the water frame
// is in the full-score window. `jitter` (0..1) replaces a fraction of decisions with random actions
// from a seeded generator, giving varied but reproducible episodes.
const game = require('./game.cjs');

const A = Object.fromEntries(game.actionNames.map((n, i) => [n, i]));

function potState(env, pot) {
  const f = (...p) => { const c = env.clip(pot, ...p); return c ? c.currentFrame : 0; };
  const clip = env.clip(pot);
  return {
    present: !!clip, idle: !!clip && clip.currentFrame === 1,
    water: f('n', 'water'), noodles: f('n', 'lamyunCut') > 1, soup: f('n', 'sup_in') > 1,
    egg: f('n', 'egg_in') > 1, onion: f('n', 'pa_in') > 1,
  };
}

function* botPlan(env, { serveFrom = 70, rng = null, jitter = 0 } = {}) {
  for (;;) {
    if (rng && rng() < jitter) { yield Math.floor(rng() * game.actionNames.length); continue; }
    let planned = null;
    for (const pot of game.POTS) {
      const s = potState(env, pot);
      if (!s.idle) continue;
      if (s.water <= 1) { planned = [A.take_jujunja, A['put_' + pot]]; break; }
      if (!s.noodles) { planned = [A.take_lamyun, A['put_' + pot]]; break; }
      if (!s.soup) { planned = [A.take_sup, A['put_' + pot]]; break; }
      if (s.water >= 65 && !s.egg) { planned = [A.take_egg, A['put_' + pot]]; break; }
      if (s.water >= 65 && !s.onion) { planned = [A.take_pa, A['put_' + pot]]; break; }
      if (s.water >= serveFrom && s.water <= 100) { planned = [A['serve_' + pot]]; break; }
    }
    if (!planned) { yield A.wait; continue; }
    for (const a of planned) yield a;
  }
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function playEpisode(env, opts = {}) {
  const plan = botPlan(env, { ...opts, rng: opts.jitter ? mulberry32(opts.botSeed || 1) : null });
  const actions = [];
  let ret = 0;
  while (!env.done) {
    const a = plan.next().value;
    actions.push(a);
    ret += env.step(a).reward;
  }
  return { actions, ret, status: env.last, frames: env.frames };
}

module.exports = { botPlan, playEpisode, potState, mulberry32, A };

if (require.main === module) {
  const { KFlashEnv } = require('../kflash/env_core.cjs');
  const env = new KFlashEnv(game, { logEvents: true, maxSteps: 5000 });
  const t0 = Date.now();
  const r = playEpisode(env, { jitter: Number(process.argv[2] || 0), botSeed: Number(process.argv[3] || 1) });
  console.log(JSON.stringify({ steps: r.actions.length, return: r.ret, ...r.status, frames: r.frames, root: env.root().currentFrame,
    ms: Date.now() - t0, events: env.events.length }));
  if (process.argv[4]) require('fs').writeFileSync(process.argv[4], JSON.stringify(env.schedule()));
}
