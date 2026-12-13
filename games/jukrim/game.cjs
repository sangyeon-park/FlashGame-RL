'use strict';
// 죽림고수 (NHN Hangame; SWF7, 30 fps, 550x450): dodge the arrows flying through a bamboo-forest ring
// with the arrow keys. The bytecode is AS2 (classes in DoInitAction, obfuscated control flow); the
// title and result art (buttons included) is imported at load time from Hangame's gosu_RES.swf
// (ImportAssets). The player (class Player, Verlet integration: pos/oldpos, speed 5) and the arrows
// (class Arrow, arrow_mc<i> in the Field clip) move every frame; touching an arrow ends the round.
// The elapsed time is kept in NHN SecurityNumberLight counters whose speed-hack check compares
// getTimer() with `new Date()`, so the page clock must run (dateMode 'clock').
//
// Actions hold a set of arrow keys (none, 4 directions, 4 diagonals) for two frames.
const fs = require('fs');
const path = require('path');

const SWF = path.join(__dirname, 'assets', 'Jukrim.swf');
const RES_URL = 'http://images.hangame.co.kr/static/flash/flashgame/game/lang/gosu_RES.swf';
const RES_PATH = path.join(__dirname, 'assets', 'original', 'hangame', 'gosu_RES.swf');
let resBytes = null;
function loadImport(url) {
  if (url !== RES_URL) throw new Error('unexpected import ' + url);
  return resBytes || (resBytes = fs.readFileSync(RES_PATH));
}
// Ruffle web ticks before the first frame on the reference page (fetch + preload of the movie and its
// ten imports with games/kflash/ruffle_mouse.py load_wait_ms); measured, see docs.
const LAUNCH_TICKS = 10;

const START_BUTTON = [275, 203];
const STATUS = { INTRO: 0, PLAY: 1, DEAD: 2 };
const MAX_ARROWS = 60;
const KEY = { LEFT: 37, UP: 38, RIGHT: 39, DOWN: 40 };
const ACTIONS = [
  ['none', []], ['up', [KEY.UP]], ['down', [KEY.DOWN]], ['left', [KEY.LEFT]], ['right', [KEY.RIGHT]],
  ['up_left', [KEY.UP, KEY.LEFT]], ['up_right', [KEY.UP, KEY.RIGHT]], ['down_left', [KEY.DOWN, KEY.LEFT]], ['down_right', [KEY.DOWN, KEY.RIGHT]],
];
const FRAMES_PER_ACTION = 2;
const PL = ['_global', 'Player', 'mc'];
const FIELDS = [
  ['#getTimer'], ['_global', 'GM', '_status'], ['_global', 'GAME', 'level'], ['_global', 'GAME', 'life'], ['_global', 'GAME', '_score', 'data'],
  [...PL, 'pos', 'x'], [...PL, 'pos', 'y'], [...PL, 'oldpos', 'x'], [...PL, 'oldpos', 'y'], [...PL, '_x'], [...PL, '_y'], [...PL, '_currentframe'],
  [...PL, '_parent', 'count', 'data'], [...PL, '_parent', 'count', 'timerOld'], [...PL, '_parent', 'count', 'timerNew'],
  ...Array.from({ length: MAX_ARROWS }, (_, i) => [[...PL, '_parent', 'arrow_mc' + i, '_x'], [...PL, '_parent', 'arrow_mc' + i, '_y']]).flat(),
];

const vmOf = env => env.player.vm;
const peek = (env, obj, name) => (obj ? vmOf(env).peekProp(obj, name) : undefined);
const asObj = (env, v) => vmOf(env).asObject(v);
const gm = env => peek(env, env.player.vm.globals, 'GM');
const status = env => peek(env, gm(env), '_status');
function playerClip(env) {
  const pl = asObj(env, peek(env, peek(env, env.player.vm.globals, 'Player'), 'mc'));
  return pl && pl.native && pl.native.dobj;
}
// SecurityNumberLight data: the value's characters as hex pairs.
function decodeSecure(data) {
  if (typeof data !== 'string') return 0;
  let s = '';
  for (let i = data.startsWith('0x') ? 2 : 0; i + 1 < data.length; i += 2) s += String.fromCharCode(parseInt(data.substr(i, 2), 16));
  const n = Number(s);
  return Number.isFinite(n) ? n : 0;
}

function start(env) {
  const find = (d, name) => { if (d.name === name) return d; for (const c of d.renderList || []) { const r = find(c, name); if (r) return r; } return null; };
  env.runUntil(() => find(env.root(), 'btnStart'), 300, 'title screen');
  env.frame(5);
  env.click(...START_BUTTON);
  env.runUntil(() => status(env) === STATUS.PLAY, 100, 'play state');
  env.held = new Set();
  env.playFrames = 0;
}

function act(env, a) {
  const want = new Set(ACTIONS[a][1]);
  for (const k of [...env.held]) if (!want.has(k)) { env.keyUp(k); env.held.delete(k); }
  for (const k of [37, 38, 39, 40]) if (want.has(k) && !env.held.has(k)) { env.keyDown(k); env.held.add(k); }
  for (let i = 0; i < FRAMES_PER_ACTION && status(env) === STATUS.PLAY; i++) { env.frame(); env.playFrames++; }
}

function arrows(env, pd) {
  const field = pd && pd.parent;
  const out = [];
  if (!field) return out;
  for (const c of field.renderList) {
    if (!c.name || !c.name.startsWith('arrow_mc') || !c.obj) continue;
    const pos = peek(env, c.obj, 'pos'), old = peek(env, c.obj, 'oldpos');
    if (!pos || !old) continue;
    const x = peek(env, pos, 'x'), y = peek(env, pos, 'y');
    out.push({ x, y, vx: x - peek(env, old, 'x'), vy: y - peek(env, old, 'y') });
  }
  return out;
}

const NEAR = 12;
const OBSERVATION_DIM = 6 + NEAR * 6 + 2;
const RING = 200;   // the arena is a circle of radius about 200 px around the field origin
function observe(env, o) {
  let i = 0;
  const pd = playerClip(env);
  const pos = pd && peek(env, pd.obj, 'pos'), old = pd && peek(env, pd.obj, 'oldpos');
  const px = pos ? peek(env, pos, 'x') : 0, py = pos ? peek(env, pos, 'y') : 0;
  const vx = old ? px - peek(env, old, 'x') : 0, vy = old ? py - peek(env, old, 'y') : 0;
  // At the ring's edge the game parks oldpos thousands of px away (pos stays put), so the raw
  // difference is not a speed there; the player's own speed is 5 px per frame, so keep it in [-2, 2].
  const speed = v => Math.max(-2, Math.min(2, v / 5));
  o[i++] = px / RING; o[i++] = py / RING; o[i++] = speed(vx); o[i++] = speed(vy);
  o[i++] = Math.min(env.playFrames || 0, 3000) / 3000;
  o[i++] = (peek(env, peek(env, env.player.vm.globals, 'GAME'), 'level') || 0) / 10;
  const as = arrows(env, pd).map(a => ({ ...a, d: Math.hypot(a.x - px, a.y - py) })).sort((a, b) => a.d - b.d);
  for (let k = 0; k < NEAR; k++) {
    const a = as[k];
    if (!a) { i += 6; continue; }
    o[i++] = 1; o[i++] = (a.x - px) / RING; o[i++] = (a.y - py) / RING; o[i++] = a.vx / 5; o[i++] = a.vy / 5; o[i++] = Math.min(a.d, RING) / RING;
  }
  o[i++] = as.length / MAX_ARROWS;
  o[i++] = Math.hypot(px, py) / RING;
  if (i !== OBSERVATION_DIM) throw new Error(`jukrim observation size ${i} != ${OBSERVATION_DIM}`);
}

// Score: seconds survived (play frames / 30); the game's own record is GAME.score (decoded).
function gameStatus(env) {
  const st = status(env);
  const GAME = peek(env, env.player.vm.globals, 'GAME');
  const record = decodeSecure(peek(env, peek(env, GAME, '_score'), 'data'));
  const seconds = (env.playFrames || 0) / 30;
  return { score: seconds, record, ended: st !== STATUS.PLAY && st !== undefined && env.playFrames > 0, success: false, progress: Math.min(seconds / 60, 1) };
}
function reward(prev, cur) { return cur.score - prev.score - (cur.ended && !prev.ended ? 1 : 0); }

module.exports = {
  id: 'jukrim', swf: SWF, syncFrame: 0, FIELDS, loadImport, launchTicks: LAUNCH_TICKS, dateMode: 'clock', remoteFiles: { [RES_URL]: RES_PATH },
  actionNames: ACTIONS.map(a => a[0]), observationDim: OBSERVATION_DIM, start, act, observe, status: gameStatus, reward, decodeSecure, playerClip, arrows,
};
