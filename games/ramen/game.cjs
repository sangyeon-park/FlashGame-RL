'use strict';
// 슈의 라면가게 (Shu's Ramen Shop, iBravo 2004; SWF6, 12 fps, 500x400 stage, mouse only).
// Rules (from the game's own bytecode): pour water from the kettle into a pot, add noodles and soup
// powder any time, add egg and green onion once the water boils (water timeline frame >= 65),
// then drag the pot onto the tray. Served bowls score 0-1000 won by water frame and toppings;
// at water frame 130 the pot burns (a spare pot replaces it, while spares last). The round lasts
// until the timer bar (_xscale -0.09 per frame, ~1111 frames) runs out: 10,000 won wins.
//
// Actions are macros of real mouse events at fixed screen points (stage pixels), found from the
// engine's mouse pick map and a sweep of the pots' drop checks (docs/comparisons/ramen_port_*.md).
const path = require('path');

const SWF = path.join(__dirname, 'assets', 'RamenShop.swf');
const POTS = ['n1', 'n2', 'n3', 'n4'];
const ITEMS = ['jujunja', 'lamyun', 'sup', 'egg', 'pa', 'top'];
const POT_PARTS = ['water', 'egg_in', 'sup_in', 'pa_in', 'lamyunCut', 'nambi', 'top_in'];

// One state line per frame for the Ruffle comparison (paths from _root).
const FIELDS = [
  ['_currentframe'], ['_framesloaded'], ['_xmouse'], ['_ymouse'], ['score_all'],
  ['life', '_currentframe'], ['time', 't', '_xscale'], ['talk', '_currentframe'], ['tar', '_currentframe'],
];
for (const pot of POTS) {
  for (const f of ['_x', '_y', '_currentframe', 'score', 'check', 'cook_check', 'cook_check2', 'press']) FIELDS.push([pot, f]);
  for (const part of POT_PARTS) FIELDS.push([pot, 'n', part, '_currentframe']);
}
for (const item of ITEMS) for (const f of [['_currentframe'], ['_x'], ['_y'], ['b', '_x'], ['b', '_y']]) FIELDS.push([item, ...f]);

// Screen points (stage px). Ingredients: kettle, noodles, soup powder, egg, green onion.
const TITLE_START = [176, 230];
const ITEM_POINTS = { jujunja: [290, 220], lamyun: [50, 95], sup: [48, 46], egg: [150, 92], pa: [160, 40] };
const ITEM_ORDER = ['jujunja', 'lamyun', 'sup', 'egg', 'pa'];
const POT_POINTS = { n1: [50, 250], n2: [164, 252], n3: [76, 188], n4: [184, 186] };    // inside the pot
const HANDLE_POINTS = { n1: [47, 285], n2: [163, 287], n3: [77, 218], n4: [193, 219] }; // pot handle (drag)
const TRAY = [420, 250];
const WAIT_FRAMES = 3;

const ACTION_NAMES = ['wait',
  ...ITEM_ORDER.map(i => 'take_' + i),
  ...POTS.map(p => 'put_' + p),
  ...POTS.map(p => 'serve_' + p)];

const WIN_FRAME = 116, GAME_FRAME = 113;   // root labels: 'win' 116, 'lose' 118

function start(env) {
  env.runUntil(() => env.root().currentFrame === 110, 2000, 'title screen');
  env.click(...TITLE_START);
  env.runUntil(() => env.root().currentFrame >= GAME_FRAME && env.clip('time', 't'), 30, 'game screen');
}

function act(env, a) {
  if (a === 0) { env.frame(WAIT_FRAMES); return; }
  if (a <= 5) { env.click(...ITEM_POINTS[ITEM_ORDER[a - 1]]); return; }
  if (a <= 9) { env.click(...POT_POINTS[POTS[a - 6]]); return; }
  const pot = POTS[a - 10];
  env.move(...HANDLE_POINTS[pot]); env.frame();
  env.down(); env.frame();
  env.move(...TRAY); env.frame();
  env.up(); env.frame();
}

const frameOf = (env, ...p) => { const c = env.clip(...p); return c && c.isClip() ? c.currentFrame : 0; };
const OBSERVATION_DIM = 8 + ITEM_ORDER.length * 2 + POTS.length * 17;

function observe(env, o) {
  let i = 0;
  const root = env.root().currentFrame;
  const t = env.clip('time', 't');
  o[i++] = t ? t.scaleX() / 100 : 0;
  o[i++] = env.num(['score_all']) / 10000;
  o[i++] = (frameOf(env, 'life') - 1) / 3;
  o[i++] = frameOf(env, 'talk') / 11;
  o[i++] = frameOf(env, 'tar') / 10;
  o[i++] = +(root >= WIN_FRAME);
  o[i++] = env.mouseX / 500;
  o[i++] = env.mouseY / 400;
  for (const item of ITEM_ORDER) {
    const f = frameOf(env, item);
    o[i++] = +(f >= 2);
    o[i++] = f / 16;
  }
  for (const pot of POTS) {
    const c = env.clip(pot);
    const w = frameOf(env, pot, 'n', 'water');
    o[i++] = c ? 1 : 0;
    o[i++] = c ? c.currentFrame / 33 : 0;
    o[i++] = w / 161;
    o[i++] = +(w > 1);
    o[i++] = +(w >= 65);
    o[i++] = +(w > 105);
    o[i++] = +(w >= 130);
    for (const part of ['lamyunCut', 'sup_in', 'egg_in', 'pa_in']) o[i++] = +(frameOf(env, pot, 'n', part) > 1);
    o[i++] = frameOf(env, pot, 'n', 'nambi') / 20;
    o[i++] = env.num([pot, 'cook_check']);
    o[i++] = env.num([pot, 'cook_check2']);
    o[i++] = c ? c.matrix.tx / 20 / 500 : 0;
    o[i++] = c ? c.matrix.ty / 20 / 400 : 0;
    o[i++] = env.num([pot, 'score']) / 1000;
  }
  if (i !== OBSERVATION_DIM) throw new Error(`ramen observation size ${i} != ${OBSERVATION_DIM}`);
}

function status(env) {
  const root = env.root().currentFrame;
  const score = env.num(['score_all']);
  const ended = root >= WIN_FRAME;
  // Ingredients currently in pots (water, noodles, soup, egg, onion): the shaping potential.
  let ingredients = 0;
  for (const pot of POTS) {
    if (!env.clip(pot)) continue;
    if (frameOf(env, pot, 'n', 'water') > 1) ingredients++;
    for (const part of ['lamyunCut', 'sup_in', 'egg_in', 'pa_in']) if (frameOf(env, pot, 'n', part) > 1) ingredients++;
  }
  return { score, ended, success: ended && score >= 10000, progress: score / 10000, ingredients };
}

// Score in thousands of won, plus 2 for a won round, plus potential-based shaping 0.1 x (change in
// ingredients in pots): serving or burning a pot gives the potential back, so over an episode the
// shaping sums to 0.1 x (ingredients left at the end) and cannot be farmed.
const SHAPING = 0.1;
function reward(prev, cur) {
  return (cur.score - prev.score) / 1000 + (cur.success && !prev.success ? 2 : 0)
    + SHAPING * (cur.ingredients - prev.ingredients);
}

module.exports = {
  id: 'ramen', swf: SWF, POTS, ITEMS, POT_PARTS, FIELDS, ITEM_POINTS, POT_POINTS, HANDLE_POINTS, TRAY,
  actionNames: ACTION_NAMES, observationDim: OBSERVATION_DIM, start, act, observe, status, reward,
};
