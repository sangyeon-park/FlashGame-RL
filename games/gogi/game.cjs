'use strict';
// 줌마의 고기굽기 (Barunson promotional game; SWF4, 20 fps, 400x300, mouse only).
// From the game's bytecode (games/gogi/assets/original/scripts):
// - A round lays out ten raw pieces on the tray (top left): /go1../go10 (w = 1), then /go11../go20 (w = 0),
//   at random spots. Root frames 85-87 loop; frame 86 marks each piece's zone k<i> from its position:
//   1 = grill (three stacked rectangles), 2 = serving plate (top right), 0 = elsewhere.
// - Pressing a piece starts a centre-locked drag (j<i> = 1) and pauses both faces; releasing it on the
//   grill turns it over: the face that was up starts (or resumes) cooking (faces a/b, clips 76 / 127).
//   A face adds 1 to the piece's m when its timeline passes "done" (frame 80 / 106) and takes it back
//   when it burns (frame 120 / 159); the timeline stops at 140 / 179.
// - A piece released on the plate is judged: m = 2 (both faces done, neither burnt) adds r * 20 to tot,
//   r (the combo) + 1, and every fifth success in a row gives 5 more time units; anything else costs one
//   of the five items and resets the combo. After ten judged pieces the next round starts.
// - The clock (time 180, one unit per 15 frames = 0.75 s) or the items running out ends the game:
//   tot >= 5000 -> root frame 90 (clear), otherwise 89.
//
// Actions are real mouse drags: grill slot i (press piece i, carry it to grill spot i, release: a piece
// already on the grill turns over), plate i (carry piece i to the plate), or wait.
const path = require('path');
const F = require('../kflash/engine/flash.cjs');

const SWF = path.join(__dirname, 'assets', 'Gogi.swf');
const TITLE_FRAME = 75, HOWTO_FRAME = 77, PLAY_FIRST = 85, FAIL_FRAME = 89, CLEAR_FRAME = 90;
const TITLE_START = [345, 265], HOWTO_START = [320, 109];
const SLOTS = 10;
// Grill spots (piece registration point = mouse with a centre lock), two rows inside zone 1.
const SPOTS = Array.from({ length: SLOTS }, (_, i) => [95 + (i % 5) * 45, i < 5 ? 165 : 230]);
const PLATE = [300, 75];
const WAIT_FRAMES = 4;
// Face timelines: [done frame, burnt frame, total frames] for round 1 (w = 1) and round 2 (w = 0).
const FACE = { 1: [80, 120, 141], 0: [106, 159, 180] };
const ACTION_NAMES = ['wait', ...SPOTS.map((_, i) => 'grill_' + (i + 1)), ...SPOTS.map((_, i) => 'plate_' + (i + 1))];

const PIECES = Array.from({ length: 20 }, (_, i) => 'go' + (i + 1));
const VARS = ['tot', 'r', 'rr', 'time', 'w', 'item', 'd'];
const FIELDS = [['_currentframe'], ['_framesloaded'], ['_xmouse'], ['_ymouse'], ...VARS.map(v => [v]),
  ...PIECES.map((_, i) => ['k' + (i + 1)]), ...PIECES.map((_, i) => ['j' + (i + 1)]),
  ...PIECES.flatMap(p => [[p, '_x'], [p, '_y'], [p, '_visible'], [p, '_currentframe'], [p, 'm'], [p, 'n'],
    [p, 'a', '_currentframe'], [p, 'b', '_currentframe'], [p, 'a', '_visible']]),
  ['item', '_currentframe'], ['jum', '_currentframe'], ['timee', '_currentframe'], ['sound', '_currentframe']];

function start(env) {
  env.runUntil(() => env.root().currentFrame === TITLE_FRAME, 300, 'title screen');
  env.click(...TITLE_START);
  env.runUntil(() => env.root().currentFrame === HOWTO_FRAME, 30, 'instructions');
  env.click(...HOWTO_START);
  env.runUntil(() => env.root().currentFrame >= PLAY_FIRST && env.root().currentFrame <= 88, 30, 'play');
}

const rootVar = (env, n) => env.num([n]);
const round = env => (env.player.vm.toNumber(env.value(['w'])) === 1 ? 1 : 0);
function pieceName(env, slot) { return 'go' + (round(env) === 1 ? slot + 1 : slot + 11); }

function hitBounds(btn) {
  const m = btn.localToGlobalMatrix();
  let b = null;
  for (const c of btn.hitArea || []) b = F.rectUnion(b, c.boundsWithTransform(F.matMul(m, c.matrix)));
  return F.rectValid(b) ? b : null;
}

// State of the piece in a slot: null when it is not on the table (hidden, judged, or between rounds).
function piece(env, slot) {
  const name = pieceName(env, slot);
  const c = env.clip(name);
  if (!c || c.visible === false || c.currentFrame >= 4) return null;
  const a = c.childByName('a'), b = c.childByName('b');
  const btn = c.renderList.find(k => k.character && k.character.type === 'button');
  if (!a || !b || !btn) return null;
  const i = Number(name.slice(2));
  const vm = env.player.vm;
  const get = n => { const v = vm.toNumber(vm.getProp(c.obj, n)); return Number.isFinite(v) ? v : 0; };
  return { name, clip: c, btn, x: c.matrix.tx / 20, y: c.matrix.ty / 20, k: rootVar(env, 'k' + i), held: rootVar(env, 'j' + i),
    m: get('m'), n: get('n'), a: a.currentFrame, b: b.currentFrame, aPlaying: a.playing, bPlaying: b.playing };
}

// A point that presses this piece's button: the hit area's centre if nothing above it takes the
// press there, else the first such point on a 3 px grid (pieces on the tray overlap).
function pressPoint(env, p) {
  const b = hitBounds(p.btn);
  if (!b) return null;
  const root = env.root();
  const ok = (x, y) => root.mousePick(x * 20, y * 20, true) === p.btn;
  const cx = Math.round((b.xMin + b.xMax) / 40), cy = Math.round((b.yMin + b.yMax) / 40);
  if (ok(cx, cy)) return [cx, cy];
  const x0 = Math.ceil(b.xMin / 20), x1 = Math.floor(b.xMax / 20), y0 = Math.ceil(b.yMin / 20), y1 = Math.floor(b.yMax / 20);
  let best = null, bestD = Infinity;
  for (let y = y0; y <= y1; y += 3) for (let x = x0; x <= x1; x += 3) {
    const d = (x - cx) ** 2 + (y - cy) ** 2;
    if (d < bestD && x > 0 && y > 0 && x < 400 && y < 300 && ok(x, y)) { best = [x, y]; bestD = d; }
  }
  return best;
}

function drag(env, from, to) {
  env.move(...from); env.frame();
  env.down(); env.frame();
  env.move(...to); env.frame(2);
  env.up(); env.frame();
}

function act(env, a) {
  const playing = () => { const f = env.root().currentFrame; return f >= PLAY_FIRST && f <= 88; };
  if (a === 0 || !playing()) { env.frame(WAIT_FRAMES); return; }
  const slot = (a - 1) % SLOTS;
  const p = piece(env, slot);
  const at = p && pressPoint(env, p);
  if (!at) { env.frame(WAIT_FRAMES); return; }
  drag(env, at, a <= SLOTS ? SPOTS[slot] : PLATE);
}

// globals (time, tot, combo, combo-to-bonus, items, judged, round), then per slot: on the table, zone
// one-hot (tray/elsewhere, grill, plate), position, m, the face cooking now (n), and per face: frame,
// done, burnt, playing; then the mouse.
const PER_SLOT = 1 + 3 + 2 + 2 + 4 * 2;
const OBSERVATION_DIM = 7 + SLOTS * PER_SLOT + 2;
function observe(env, o) {
  let i = 0;
  o[i++] = rootVar(env, 'time') / 180;
  o[i++] = rootVar(env, 'tot') / 5000;
  o[i++] = rootVar(env, 'r') / 30;
  o[i++] = rootVar(env, 'rr') / 5;
  o[i++] = rootVar(env, 'item') / 5;
  o[i++] = rootVar(env, 'd') / 10;
  const w = round(env);
  o[i++] = w;
  const [done, burnt, total] = FACE[w];
  for (let s = 0; s < SLOTS; s++) {
    const p = piece(env, s);
    if (!p) { i += PER_SLOT; continue; }
    o[i++] = 1;
    o[i++] = +(p.k !== 1 && p.k !== 2); o[i++] = +(p.k === 1); o[i++] = +(p.k === 2);
    o[i++] = p.x / 400; o[i++] = p.y / 300;
    o[i++] = p.m / 2; o[i++] = p.n;
    for (const [f, playing] of [[p.a, p.aPlaying], [p.b, p.bPlaying]]) {
      o[i++] = f / total; o[i++] = +(f >= done); o[i++] = +(f >= burnt); o[i++] = +!!playing;
    }
  }
  o[i++] = env.mouseX / 400;
  o[i++] = env.mouseY / 300;
  if (i !== OBSERVATION_DIM) throw new Error(`gogi observation size ${i} != ${OBSERVATION_DIM}`);
}

// cooked: done-and-not-burnt faces (m) summed over the pieces still on the table that can still be served
// (m <= 2: a face adds 1 each time its timeline passes the done frame, so turning a piece over and over can
// push m past 2, and only m = 2 scores).
function status(env) {
  const root = env.root().currentFrame;
  const tot = rootVar(env, 'tot');
  let cooked = 0;
  for (let s = 0; s < SLOTS; s++) { const p = piece(env, s); if (p && p.m >= 0 && p.m <= 2) cooked += p.m; }
  return { score: tot, items: rootVar(env, 'item'), cooked, round: round(env), ended: root === FAIL_FRAME || root === CLEAR_FRAME,
    success: root === CLEAR_FRAME, progress: Math.min(1, tot / 5000) };
}
// Reward v4 (2026-11-10). v1 = points/500 - items lost + 5 clear left PPO waiting forever (a first good serve is
// worth 0.04, a raw one -1). v2 added +1 per good serve and a cooking potential 0.2 * cooked (a face turning
// done +0.2, burning -0.2; serving a piece removes its faces from the potential, which the serve reward
// outweighs); PPO then served seven pieces and never judged the three burnt ones (-1 each), so the next ten
// pieces never came. v3: an item lost costs 0.25 and every new set of ten pieces (w flips) gives +2; PPO then
// farmed the cooking potential by turning a piece over until m = 6. v4: only servable pieces (m <= 2) count.
// Points / 500, +1 per good serve (the score went up), -0.25 per item lost, +2 per new set, +5 for the clear,
// plus the cooking potential.
const SERVE = 1, COOK = 0.2, ITEM = 0.25, ROUND = 2;
function reward(prev, cur) {
  return (cur.score - prev.score) / 500 + (cur.score > prev.score ? SERVE : 0) - ITEM * Math.max(0, prev.items - cur.items)
    + COOK * (cur.cooked - prev.cooked) + (cur.round !== prev.round && !cur.ended ? ROUND : 0) + (cur.success && !prev.success ? 5 : 0);
}

module.exports = {
  id: 'gogi', swf: SWF, syncFrame: 2, FIELDS, SLOTS, SPOTS, PLATE, FACE, SERVE, COOK, ITEM, ROUND, piece, pressPoint, round,
  actionNames: ACTION_NAMES, observationDim: OBSERVATION_DIM, start, act, observe, status, reward,
};
