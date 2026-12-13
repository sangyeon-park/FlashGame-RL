'use strict';
// Generic episode wrapper for the Korean flash games: the original SWF runs unmodified in the
// headless engine and every action is a macro of real mouse events (move/down/up) delivered between
// frames, exactly as Ruffle web receives pointer events. Each game module (games/<id>/game.cjs)
// supplies the start sequence, the action macros, the observation and the score/terminal state.
//
// Game module interface:
//   id, swf, observationDim, actionNames[]
//   start(env)                 drive the menus from load to the first playable frame
//   act(env, action)           deliver one macro action (env.move/down/up/frames)
//   observe(env, out)          fill a Float32Array(observationDim)
//   status(env) -> {score, ended, success, progress}
//   reward(prev, cur) -> number (optional; default: score difference)
const fs = require('fs');
const { parseSwf } = require('./engine/swf.cjs');
const { Player } = require('./engine/player.cjs');

const STATS = ['reward', 'terminated', 'truncated', 'steps', 'episode_return', 'progress', 'score', 'success', 'frames', 'halted'];
const parsed = new Map();
function loadSwf(file) {
  if (!parsed.has(file)) { const bytes = fs.readFileSync(file); parsed.set(file, { swf: parseSwf(bytes), size: bytes.length }); }
  return parsed.get(file);
}
// Ruffle seeds AVM1 random() from the page clock (timestamp micros as u32); the env seed is that clock in ms.
function rngSeed(clockMs) { return (Number(BigInt(clockMs) * 1000n % 4294967296n)) || 1; }

class KFlashEnv {
  constructor(game, { seed = 1, maxSteps = 2000, logEvents = false } = {}) {
    this.game = game;
    this.maxSteps = maxSteps;
    this.logEvents = logEvents;
    this.obs = new Float32Array(game.observationDim);
    this.reset(seed);
  }
  reset(seed = this.seed) {
    const { swf, size } = loadSwf(this.game.swf);
    this.seed = seed >>> 0 || 1;
    this.player = new Player(swf, { seed: rngSeed(this.seed), swfBytes: size, clockMs: this.seed,
      // KFLASH_LAUNCH_TICKS overrides the game's launch (Ruffle ticks before the first frame) so that an
      // episode can be regenerated for the launch a Ruffle web run actually took (verify_kflash_ruffle).
      loadImport: this.game.loadImport || null, launchTicks: process.env.KFLASH_LAUNCH_TICKS ? Number(process.env.KFLASH_LAUNCH_TICKS) : (this.game.launchTicks || 0), dateMode: this.game.dateMode || 'pinned' });
    this.frames = 0;
    this.syncFrame = null;   // first frame whose root frame reaches game.syncFrame (see run_engine.cjs)
    this.steps = 0;
    this.episodeReturn = 0;
    this.done = false;
    this.terminated = this.truncated = false;
    this.events = this.logEvents ? [] : null;
    this.mouseX = 0; this.mouseY = 0;
    this.game.start(this);
    this.startFrame = this.frames;
    this.last = this.game.status(this);
    return this.observation();
  }
  // ------------------------------------------------------------ primitives used by game modules
  frame(n = 1) {
    for (let i = 0; i < n; i++) {
      this.player.runFrame();
      this.frames++;
      if (this.syncFrame === null && this.player.root.currentFrame >= (this.game.syncFrame || 0)) this.syncFrame = this.frames;
    }
  }
  log(type, x, y) { if (this.events) this.events.push([this.frames, type, x, y]); }
  move(x, y) {
    if (this.frames < 1) throw new Error('mouse input before the first frame');
    this.mouseX = x; this.mouseY = y;
    this.log('move', x, y); this.player.mouseMove(x, y);
  }
  down() { this.log('down', this.mouseX, this.mouseY); this.player.mouseDown(this.mouseX, this.mouseY); }
  // Keyboard (Flash key codes, e.g. 37-40 arrows); Ruffle gets KeyboardEvents on the player element.
  keyDown(code) { this.log('keydown', code, null); this.player.keyDown(code); }
  keyUp(code) { this.log('keyup', code, null); this.player.keyUp(code); }
  up() { this.log('up', this.mouseX, this.mouseY); this.player.mouseUp(this.mouseX, this.mouseY); }
  click(x, y, gap = 1) { this.move(x, y); this.frame(gap); this.down(); this.frame(gap); this.up(); this.frame(gap); }
  runUntil(pred, limit, what) {
    for (let i = 0; i < limit; i++) { if (pred()) return; this.frame(); }
    if (!pred()) throw new Error(`${this.game.id}: ${what} not reached in ${limit} frames`);
  }
  root() { return this.player.root; }
  clip(...path) {
    let o = this.player.root;
    for (const k of path) { o = o && o.childByName ? o.childByName(k) : undefined; if (!o) return undefined; }
    return o;
  }
  value(path) { // AVM1 variable on a clip, e.g. ['n1', 'score']
    const obj = path.length > 1 ? this.clip(...path.slice(0, -1)) : this.player.root;
    if (!obj || !obj.obj) return undefined;
    return this.player.vm.getProp(obj.obj, path[path.length - 1]);
  }
  num(path, fallback = 0) {
    const v = this.value(path);
    const n = typeof v === 'number' ? v : (v === undefined ? NaN : this.player.vm.toNumber(v));
    return Number.isFinite(n) ? n : fallback;
  }
  // ------------------------------------------------------------ RL interface
  step(action) {
    if (this.done) throw new Error('step after done');
    if (!(action >= 0 && action < this.game.actionNames.length)) throw new Error('bad action ' + action);
    this.game.act(this, action);
    this.steps++;
    const cur = this.game.status(this);
    let reward = this.game.reward ? this.game.reward(this.last, cur) : cur.score - this.last.score;
    this.last = cur;
    this.terminated = !!cur.ended || !!this.player.halted;
    this.truncated = !this.terminated && this.steps >= this.maxSteps;
    this.done = this.terminated || this.truncated;
    this.episodeReturn += reward;
    return { reward, terminated: this.terminated, truncated: this.truncated };
  }
  observation() { this.obs.fill(0); this.game.observe(this, this.obs); return this.obs; }
  stats(reward = 0) {
    const s = this.last;
    return Float32Array.from([reward, +this.terminated, +this.truncated, this.steps, this.episodeReturn, s.progress || 0,
      s.score || 0, +!!s.success, this.frames - this.startFrame, +!!this.player.halted]);
  }
  // Ruffle replay schedule ({tick: [[type, x, y], ...]}) for games/kflash/ruffle_mouse.py with the
  // harness SWF: the harness reports S<t> during frame t+1, so events after env frame f belong to tick
  // f-1; with game.syncFrame, ticks count from the sync line, i.e. tick f - syncFrame.
  schedule() {
    const out = {};
    const base = this.game.syncFrame ? this.syncFrame : 1;
    for (const [f, type, x, y] of this.events || []) {
      if (f - base < 0) throw new Error('input event before the sync frame');
      (out[String(f - base)] ||= []).push(type === 'keydown' || type === 'keyup' ? [type, x] : [type, x, y]);
    }
    return out;
  }
}

function loadGame(id) { return require(`../${id}/game.cjs`); }

module.exports = { KFlashEnv, STATS, loadGame, rngSeed };
