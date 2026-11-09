'use strict';
// 눈빛보내기 1 (Korean release of a Japanese school "love beam" game; SWF8, 18 fps, 600x300, mouse only).
// From the bytecode (root frame 77): the heroine walks toward the pointer (stop / walk / run by its
// horizontal distance), rolling over a boy's button locks on, holding the button fires the love beam
// (his gauge rises while the score rises and love falls), a rival girl's beam turns it into a
// clicking contest (renda), teachers punish beaming in sight, and stairs buttons change floors. A
// boy at gauge 100 drops a heart (worth more after beating rivals' beams) that the heroine must walk
// over to collect its score and love. The round lasts until the clock (kaiten += 0.2222 per frame,
// 1,620 frames); then remaining love converts to score (5 love -> 25 points).
//
// Actions are pointer macros relative to what is on screen (the heroine, the nearest boys, the stairs
// buttons), each lasting two frames. random() is seeded from the page clock like Ruffle.
// Reward: score gained / 1000 (a whole round is the final score / 1000).
const fs = require('fs');
const path = require('path');
const { parseSwf } = require('../kflash/engine/swf.cjs');
const F = require('../kflash/engine/flash.cjs');

const SWF = path.join(__dirname, 'assets', 'Nunbit1.swf');
const PLAY_FRAME = 77, TITLE_FRAME = 20, HOWTO_FRAME = 34;
const TITLE_START = [188, 255], HOWTO_GO = [300, 280];

// Named clips of the play frame (root frame 77), from the SWF's own placements.
const names = (() => {
  const swf = parseSwf(fs.readFileSync(SWF));
  const out = new Set();
  for (const t of swf.root.frames[PLAY_FRAME - 1].tags) if (t.tag === 'place' && t.name) out.add(t.name);
  return [...out];
})();
const MEN = names.filter(n => n.startsWith('man_')).sort();
const ENEMIES = names.filter(n => n.startsWith('enemy_')).sort();
const TEACHERS = ['teacher1_mc', 'teacher2_mc'];
// A boy whose gauge reaches 100 drops a heart (heart_<boy>_mc, labels: 1 none, 5/23/41/59/77/95 pop-out
// levels 1-6 worth 500/1,500/3,000/5,000/10,000/25,000 points, 113 got); walking over it scores.
const HEARTS = names.filter(n => n.startsWith('heart_')).sort();
const HEART_POP = 5, HEART_GOT = 113;

const VARS = ['score', 'love', 'kaiten', 'floar', 'speed', 'idou', 'rock', 'beam_fire', 'renda', 'finish', 'gameover', 'hensin',
  'attention', 'attack_teacher', 'timestop', 'huttobi', 'ninsu', 'enemy_beam', 'heart_score', 'limitLeft', 'limitRight',
  'maxLeft', 'maxRight', 'kaidan_up', 'kaidan_down'];
const FIELDS = [['_currentframe'], ['_framesloaded'], ['_xmouse'], ['_ymouse'], ...VARS.map(v => [v]),
  ['heroine_mc', '_x'], ['heroine_mc', '_y'], ['heroine_mc', '_currentframe'], ['heroine_mc', 'loose'],
  ...TEACHERS.flatMap(t => [[t, '_x'], [t, '_y'], [t, '_currentframe']]),
  ...MEN.flatMap(m => [[m, '_x'], [m, '_y'], [m, 'gage'], [m, '_currentframe']]),
  ...ENEMIES.flatMap(e => [[e, '_x'], [e, '_currentframe']]),
  ...HEARTS.flatMap(h => [[h, '_x'], [h, '_y'], [h, '_currentframe']]),
  ['h_number'], ['up_btn_mc', '_currentframe'], ['down_btn_mc', '_currentframe']];

const MOVES = [-300, -100, 0, 100, 300];
const ACTION_NAMES = ['release', ...MOVES.map(d => `point_${d}`), 'beam_boy1', 'beam_boy2', 'beam_boy3', 'click_fast', 'stairs_up', 'stairs_down'];
const FRAMES_PER_ACTION = 2;
const clamp = (v, a, b) => Math.max(a, Math.min(b, Math.round(v)));

function start(env) {
  env.runUntil(() => env.root().currentFrame === TITLE_FRAME, 600, 'title screen');
  env.click(...TITLE_START);
  env.runUntil(() => env.root().currentFrame === HOWTO_FRAME, 200, 'how-to-play screen');
  env.click(...HOWTO_GO);
  env.runUntil(() => env.root().currentFrame === PLAY_FRAME && env.clip('heroine_mc'), 300, 'play screen');
}

const num = (env, clip, name) => { const c = env.clip(clip); return c && c.obj ? env.player.vm.toNumber(env.player.vm.getProp(c.obj, name)) : NaN; };
const bool = (env, clip, name) => { const c = env.clip(clip); return !!(c && c.obj && env.player.vm.toBool(env.player.vm.getProp(c.obj, name))); };
const rootBool = (env, name) => env.player.vm.toBool(env.value([name]));

// Stage bounds (twips) of a button's hit area: the lock-on buttons have no up-state graphics, so their
// display bounds are empty.
function hitBounds(btn) {
  const m = btn.localToGlobalMatrix();
  let b = null;
  for (const c of btn.hitArea || []) b = F.rectUnion(b, c.boundsWithTransform(F.matMul(m, c.matrix)));
  return F.rectValid(b) ? b : null;
}

// Boys on screen whose lock-on button can be reached, nearest to the heroine first.
function boys(env) {
  const h = env.clip('heroine_mc');
  if (!h) return [];
  const hx = h.matrix.tx / 20;
  const out = [];
  for (const m of MEN) {
    const c = env.clip(m);
    if (!c || c.visible === false) continue;
    const btn = c.childByName('rock_btn');
    const b = btn && hitBounds(btn);
    if (!b) continue;
    const x = (b.xMin + b.xMax) / 40, y = (b.yMin + b.yMax) / 40;
    if (x < 5 || x > 595 || y < 5 || y > 295) continue;
    out.push({ name: m, clip: c, x, y, d: Math.abs(x - hx) });
  }
  return out.sort((a, b) => a.d - b.d || (a.name < b.name ? -1 : 1));
}
// Hearts that have popped out and can still be picked up on this floor, nearest first.
function hearts(env) {
  const h = env.clip('heroine_mc');
  if (!h) return [];
  const hx = h.matrix.tx / 20;
  const out = [];
  for (const n of HEARTS) {
    const c = env.clip(n);
    if (!c || c.currentFrame < HEART_POP || c.currentFrame >= HEART_GOT) continue;
    const x = c.matrix.tx / 20, y = c.matrix.ty / 20;
    if (y > 400) continue;            // on another floor (mens_heart parks it at y 500)
    out.push({ name: n, clip: c, x, y, d: Math.abs(x - hx), level: Math.min(6, 1 + Math.floor((c.currentFrame - HEART_POP) / 18)) });
  }
  return out.sort((a, b) => a.d - b.d || (a.name < b.name ? -1 : 1));
}
function buttonPoint(env, clipName) {
  const c = env.clip(clipName);
  if (!c || c.visible === false) return null;
  const b = c.worldBounds();
  if (!b) return null;
  const x = (b.xMin + b.xMax) / 40, y = (b.yMin + b.yMax) / 40;
  return x >= 0 && x <= 600 && y >= 0 && y <= 300 ? [clamp(x, 1, 599), clamp(y, 1, 299)] : null;
}

function act(env, a) {
  const name = ACTION_NAMES[a];
  const h = env.clip('heroine_mc');
  const hx = h ? h.matrix.tx / 20 : 300, hy = h ? h.matrix.ty / 20 : 260;
  const down = env.player.mouse.down;
  if (name === 'release') { if (down) env.up(); env.frame(FRAMES_PER_ACTION); return; }
  if (name.startsWith('point_')) {
    env.move(clamp(hx + Number(name.slice(6)), 2, 598), clamp(hy - 60, 2, 298));
    if (down) env.up();
    env.frame(FRAMES_PER_ACTION);
    return;
  }
  if (name.startsWith('beam_boy')) {
    const b = boys(env)[Number(name.slice(8)) - 1];
    if (b) {
      // Lock-on happens on rollOver, which a held button does not give (that is dragOver): release
      // first unless the beam is already locked.
      if (down && !rootBool(env, 'rock')) env.up();
      env.move(clamp(b.x, 1, 599), clamp(b.y, 1, 299));
      if (!env.player.mouse.down) env.down();
    }
    env.frame(FRAMES_PER_ACTION);
    return;
  }
  if (name === 'click_fast') {
    if (down) env.up();
    env.down(); env.frame(); env.up(); env.frame();
    return;
  }
  const p = buttonPoint(env, name === 'stairs_up' ? 'up_btn_mc' : 'down_btn_mc');
  if (p) { if (down) env.up(); env.move(...p); env.down(); env.frame(); env.up(); env.frame(); }
  else env.frame(FRAMES_PER_ACTION);
}

const NEAR_BOYS = 4, NEAR_ENEMIES = 3, NEAR_HEARTS = 2;
const OBSERVATION_DIM = 6 + 4 + 15 + 5 + NEAR_BOYS * 8 + NEAR_ENEMIES * 4 + TEACHERS.length * 4 + NEAR_HEARTS * 4 + 4 + 2;
function observe(env, o) {
  let i = 0;
  const h = env.clip('heroine_mc');
  const hx = h ? h.matrix.tx / 20 : 300, hy = h ? h.matrix.ty / 20 : 260;
  const v = n => { const x = env.player.vm.toNumber(env.value([n])); return Number.isFinite(x) ? x : 0; };
  o[i++] = v('kaiten') / 360;
  o[i++] = v('love') / 900;
  o[i++] = Math.log1p(Math.max(0, v('score'))) / 10;
  o[i++] = v('speed') / 15;
  o[i++] = v('ninsu') / 10;
  o[i++] = v('enemy_beam') / 5;
  for (let f = 1; f <= 4; f++) o[i++] = +(v('floar') === f);
  for (const n of ['rock', 'beam_fire', 'renda', 'hensin', 'attention', 'attack_teacher', 'timestop', 'huttobi', 'finish', 'gameover',
    'limitLeft', 'limitRight', 'maxLeft', 'maxRight', 'heart_score']) o[i++] = +rootBool(env, n);
  o[i++] = hx / 600; o[i++] = hy / 300;
  o[i++] = +bool(env, 'heroine_mc', 'migi'); o[i++] = +bool(env, 'heroine_mc', 'loose');
  o[i++] = +env.player.mouse.down;
  const bs = boys(env);
  for (let k = 0; k < NEAR_BOYS; k++) {
    const b = bs[k];
    if (!b) { i += 8; continue; }
    o[i++] = 1; o[i++] = (b.x - hx) / 600; o[i++] = (b.y - hy) / 300;
    o[i++] = (num(env, b.name, 'gage') || 0) / 100;
    for (const f of ['contact', 'man_down', 'otita', 'gyaa']) o[i++] = +bool(env, b.name, f);
  }
  const es = ENEMIES.map(n => env.clip(n)).filter(c => c && c.visible !== false && c.matrix.tx / 20 > -50 && c.matrix.tx / 20 < 650)
    .map(c => ({ c, d: Math.abs(c.matrix.tx / 20 - hx) })).sort((a, b) => a.d - b.d);
  for (let k = 0; k < NEAR_ENEMIES; k++) {
    const e = es[k];
    if (!e) { i += 4; continue; }
    o[i++] = 1; o[i++] = (e.c.matrix.tx / 20 - hx) / 600; o[i++] = (e.c.matrix.ty / 20 - hy) / 300;
    o[i++] = +env.player.vm.toBool(env.player.vm.getProp(e.c.obj, 'beam'));
  }
  for (const t of TEACHERS) {
    const c = env.clip(t);
    const on = c && c.matrix.tx / 20 > -50 && c.matrix.tx / 20 < 650;
    o[i++] = +!!on; o[i++] = on ? (c.matrix.tx / 20 - hx) / 600 : 0; o[i++] = on ? (c.matrix.ty / 20 - hy) / 300 : 0;
    o[i++] = on ? c.currentFrame / 100 : 0;
  }
  const hs = hearts(env);
  for (let k = 0; k < NEAR_HEARTS; k++) {
    const e = hs[k];
    if (!e) { i += 4; continue; }
    o[i++] = 1; o[i++] = (e.x - hx) / 600; o[i++] = (e.y - hy) / 300; o[i++] = e.level / 6;
  }
  o[i++] = +!!buttonPoint(env, 'up_btn_mc'); o[i++] = +!!buttonPoint(env, 'down_btn_mc');
  o[i++] = (env.mouseX - hx) / 600; o[i++] = (env.mouseY - hy) / 300;
  o[i++] = env.mouseX / 600; o[i++] = env.mouseY / 300;
  if (i !== OBSERVATION_DIM) throw new Error(`nunbit observation size ${i} != ${OBSERVATION_DIM}`);
}

// The round is over once the clock has run out and the remaining love has been counted into the
// score (love below -100), or on game over (love at 0 or caught by a teacher).
function status(env) {
  const v = n => { const x = env.player.vm.toNumber(env.value([n])); return Number.isFinite(x) ? x : 0; };
  const score = v('score');
  const finish = rootBool(env, 'finish'), gameover = rootBool(env, 'gameover');
  const counted = finish && rootBool(env, 'heart_score') && v('love') < -100;
  const ended = env.root().currentFrame !== PLAY_FRAME || counted || gameover;
  return { score, ended, success: counted && !gameover, progress: v('kaiten') / 360 };
}
function reward(prev, cur) { return (cur.score - prev.score) / 1000; }

module.exports = {
  id: 'nunbit', swf: SWF, syncFrame: 2, FIELDS, MEN, ENEMIES, TEACHERS, HEARTS, boys, hearts, buttonPoint,
  actionNames: ACTION_NAMES, observationDim: OBSERVATION_DIM, start, act, observe, status, reward,
};
