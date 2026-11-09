'use strict';
// Dad 'n Me MDP on the headless engine: observation, 36 meaningful key combinations, reward.
// The game itself is the unmodified SWF; harness variant 'env' only waits for the preload
// and enters root frame 3 exactly as the Ruffle comparison harness does.
const fs = require('fs');
const path = require('path');
const { parseSwf } = require('./swf.cjs');
const { Player } = require('./player.cjs');
const { build, KEY_BITS } = require('./harness.cjs');
const { ClipRef, AvmObject } = require('./flash.cjs');

const ORIGINAL = path.join(__dirname, 'assets', 'DadNMe.swf');

// Key mask bits: A=1, S=2, left=4, up=8, right=16, down=32.
const DIRECTIONS = [0, 8, 8 | 16, 16, 16 | 32, 32, 32 | 4, 4, 4 | 8]; // none, N, NE, E, SE, S, SW, W, NW
const BUTTONS = [0, 1, 2, 3]; // none, A (punch), S (kick/knife), A+S (uppercut)
const ACTIONS = [];
for (const d of DIRECTIONS) for (const b of BUTTONS) ACTIONS.push(d | b);

const DUDE_LABELS = ['stand', 'walk', 'dash', 'punch1_1', 'punch1_2', 'punch1_3', 'punch1_4', 'punch2_1', 'punch2_2',
  'punch2_3', 'knife1', 'knife2', 'jugglehit1', 'jugglehit2', 'jugglehit3', 'uppercut', 'stomp', 'dashslam', 'dashpunch',
  'crazy', 'grab', 'carry', 'throw', 'throw2', 'grabhit1', 'grabhit2', 'skeleton', 'juggle1', 'bounce1', 'bounce2',
  'hitground1', 'pickup_item', 'throw_item', 'flinch1', 'knuckles', 'frenzied', 'powerup', 'die'];
const ENEMY_GROUPS = {
  stand: 0, walk: 1, jameswalk: 1, soccerwalk: 1, ninjawalk: 1, helmetwalk: 1,
  hit1: 2, hit2: 2, hit3: 2, hit4: 2, knockback1: 2, knockback2: 2,
  juggle1: 3, bounce1: 3, bounce2: 3, thrown: 3, thrown2: 3, hitground1: 4,
  grabbed: 5, grabhit1: 5, grabhit2: 5,
  punch1: 6, punch2: 6, punch3: 6, punch4: 6, jamesshoot: 6, ninjakick: 6, ninjajump: 6, ninjaspin: 6,
  helmetattack: 6, soccerslide: 6, crazy: 6, frenzy: 6, reload: 6,
  sandbox: 7, sandboxcry: 7, swing: 7, atv: 7, intro: 7, wait: 8, soccerwait: 8, blank: 9, reset: 9,
};
const ENEMY_SLOTS = 6, ENEMY_FEATURES = 17 + 10, OBJECT_SLOTS = 3, OBJECT_FEATURES = 6;
const GLOBAL_FEATURES = 10, DUDE_FEATURES = 27 + DUDE_LABELS.length + 1;
const OBSERVATION_DIM = GLOBAL_FEATURES + DUDE_FEATURES + ENEMY_SLOTS * ENEMY_FEATURES + OBJECT_SLOTS * OBJECT_FEATURES;
const STATS = ['reward', 'terminated', 'truncated', 'steps', 'episode_return', 'progress', 'score', 'success',
  'checkpoint', 'kills', 'frames', 'health'];

const REWARD = { checkpoint: 1.0, kill: 0.25, damage_dealt: 0.005, scroll: 0.0005, damage_taken: 0.005,
  step: 0.0005, death: 1.0, clear: 5.0 };

let sharedSwf = null;
function envSwf() {
  if (!sharedSwf) {
    const bytes = build({ original: ORIGINAL, variant: 'env' });
    sharedSwf = { swf: parseSwf(bytes), length: bytes.length };
  }
  return sharedSwf;
}
function labelTable(sprite) {
  if (sprite.labelByFrame) return sprite.labelByFrame;
  const table = new Array(sprite.frames.length + 2).fill(null);
  const starts = Object.entries(sprite.labels).sort((a, b) => a[1] - b[1]);
  for (let f = 1; f < table.length; f++) {
    let best = null, start = 0;
    for (const [name, frame] of starts) if (frame <= f) { best = name; start = frame; }
    table[f] = best === null ? null : [best, start];
  }
  sprite.labelByFrame = table;
  return table;
}

class DadGame {
  constructor({ seed = 1, maxSteps = 20000, actionRepeat = 2, logMasks = false } = {}) {
    this.maxSteps = maxSteps;
    this.actionRepeat = actionRepeat;
    this.logMasks = logMasks;
    this.reset(seed);
  }
  num(o, name) { const v = this.vm.getProp(o, name); return typeof v === 'number' && Number.isFinite(v) ? v : 0; }
  flag(o, name) { const v = this.vm.getProp(o, name); return v === true ? 1 : 0; }
  obj(o, name) { return this.vm.asObject(this.vm.getProp(o, name)); }
  reset(seed) {
    const { swf, length } = envSwf();
    this.seed = seed >>> 0 || 1;
    this.player = new Player(swf, { seed: this.seed, swfBytes: length });
    this.vm = this.player.vm;
    this.frames = 0;
    // Input per level frame j (j-th frame after entering root frame 3), as the Ruffle harness replays it.
    this.maskLog = this.logMasks ? [0] : null;
    // Level entry and the scripted car intro: no input reaches the game before Dad exists.
    for (let i = 0; i < 2000 && !this.dude(); i++) this.frame(0);
    if (!this.dude()) throw new Error('Dad never spawned');
    this.steps = 0;
    this.episodeReturn = 0;
    this.done = false;
    this.success = false;
    this.totalKills = 0;
    this.lastFrames = 0;
    this.snapshot = this.measure();
    this.maxScroll = this.snapshot.scroll;
    return this.observation();
  }
  game() { const g = this.player.root.childByName('game'); return g && !g.removed ? g : null; }
  dude() { const g = this.game(); const d = g && g.childByName('dude1'); return d && !d.removed ? d : null; }
  frame(mask) {
    const p = this.player;
    if (this.maskLog) {
      const g = this.vm.globals;
      if (this.vm.getProp(g, 'rlStarted') === true) this.maskLog[this.vm.getProp(g, 'rlTick') + 1] = mask;
    }
    p.keys.clear();
    for (const [code, bit] of KEY_BITS) if (mask & (1 << bit)) p.keys.add(code);
    p.runFrame();
    this.frames++;
  }
  enemies() {
    const g = this.game();
    if (!g) return [];
    const go = g.obj, out = [];
    const total = Math.min(64, Math.max(0, Math.floor(this.num(go, 'total_kids'))));
    for (let i = 1; i <= total; i++) {
      const c = g.childByName('kid' + i);
      if (c && !c.removed && c.obj) out.push(c);
    }
    return out;
  }
  measure() {
    const g = this.game(), d = this.dude();
    const m = { checkpoint: 0, health: 0, scroll: 0, enemy: new Map(), alive: d !== null, root: this.player.root.currentFrame };
    if (!g) return m;
    const go = g.obj;
    m.checkpoint = this.num(go, 'checkpoint');
    m.scroll = -this.num(go, 'game_x');
    if (d) { m.health = this.num(d.obj, 'health'); m.alive = this.vm.getProp(d.obj, 'alive') !== false && m.health > 0; }
    for (const c of this.enemies()) {
      m.enemy.set(c.uid, { health: this.num(c.obj, 'health'), alive: this.vm.getProp(c.obj, 'alive') === true });
    }
    return m;
  }
  step(action) {
    if (this.done) throw new Error('step after episode end');
    const mask = ACTIONS[action];
    if (mask === undefined) throw new Error('action must be 0..35');
    let reward = 0;
    let ended = false;
    for (let r = 0; r < this.actionRepeat && !ended; r++) {
      this.frame(mask);
      const now = this.measure(), was = this.snapshot;
      reward += REWARD.checkpoint * Math.max(0, now.checkpoint - was.checkpoint);
      for (const [uid, e] of now.enemy) {
        const before = was.enemy.get(uid);
        if (!before) continue;
        if (before.alive) reward += REWARD.damage_dealt * Math.max(0, before.health - e.health);
        if (before.alive && !e.alive) { reward += REWARD.kill; this.totalKills++; }
      }
      if (now.scroll > this.maxScroll) { reward += REWARD.scroll * (now.scroll - this.maxScroll); this.maxScroll = now.scroll; }
      reward -= REWARD.damage_taken * Math.max(0, was.health - now.health);
      this.snapshot = now;
      if (now.root === 5) { this.success = true; ended = true; reward += REWARD.clear; }
      else if (!now.alive || now.root === 6) { ended = true; reward -= REWARD.death; }
    }
    reward -= REWARD.step;
    this.steps++;
    this.episodeReturn += reward;
    const terminated = ended;
    const truncated = !ended && this.steps >= this.maxSteps;
    this.done = terminated || truncated;
    return { reward, terminated, truncated };
  }
  progress() { return this.snapshot.checkpoint + Math.min(1, this.totalKills / 1000); }
  stats(reward) {
    const s = new Float32Array(STATS.length);
    s[0] = reward; s[1] = this.done && !this.truncatedFlag() ? 1 : 0; s[2] = this.truncatedFlag() ? 1 : 0;
    s[3] = this.steps; s[4] = this.episodeReturn; s[5] = this.snapshot.checkpoint + (this.success ? 1 : 0);
    s[6] = this.totalKills; s[7] = this.success ? 1 : 0; s[8] = this.snapshot.checkpoint; s[9] = this.totalKills;
    s[10] = this.frames; s[11] = this.snapshot.health;
    return s;
  }
  truncatedFlag() { return this.done && !this.success && this.snapshot.alive && this.snapshot.root !== 6 && this.steps >= this.maxSteps; }

  observation() {
    const o = new Float32Array(OBSERVATION_DIM);
    const g = this.game(), d = this.dude();
    if (!g || !d) return o;
    const vm = this.vm, go = g.obj, dobj = d.obj;
    const gx = this.num(go, 'game_x'), gy = this.num(go, 'game_y');
    const lbr = this.obj(go, 'limit_bottomright'), ltl = this.obj(go, 'limit_topleft');
    const right = lbr ? this.num(lbr, 'x') : 0, left = ltl ? this.num(ltl, 'x') : 0;
    const top = ltl ? this.num(ltl, 'y') : 0, bottom = lbr ? this.num(lbr, 'y') : 1;
    const x = this.num(dobj, 'x'), y = this.num(dobj, 'y');
    const enemies = this.enemies();
    let k = 0;
    const put = v => { o[k++] = Number.isFinite(v) ? Math.max(-10, Math.min(10, v)) : 0; };
    // Global
    put(this.num(go, 'checkpoint') / 10);
    put(Math.max(0, this.num(go, 'kills_goal') - this.num(go, 'kills')) / 6);
    put(this.num(go, 'combo_count') / 10);
    put((right - x) / 1000);
    put((x - left) / 1000);
    put((right + gx - 640) / 640);
    const arrow = this.player.root.childByName('go_arrow');
    put(arrow && arrow.currentFrame > 1 ? 1 : 0);
    const alive = enemies.filter(c => vm.getProp(c.obj, 'alive') === true);
    put(alive.length / 6);
    put(alive.some(c => this.num(c.obj, 'name') >= 100) ? 1 : 0);
    put(this.steps / this.maxSteps);
    // Dad
    put((x + gx) / 640); put((y + gy) / 480); put((y - top) / Math.max(1, bottom - top));
    put(d.scaleX() > 0 ? 1 : -1);
    put(this.num(dobj, 'health') / Math.max(1, this.num(dobj, 'health_max')));
    put(this.num(dobj, 'rage') / Math.max(1, this.num(dobj, 'rage_goal')));
    for (const f of ['dashing', 'punching', 'punched', 'punched2', 'walking', 'onground', 'nohit']) put(this.flag(dobj, f));
    const group = this.num(dobj, 'punch_group');
    for (let i = 0; i <= 5; i++) put(group === i ? 1 : 0);
    put(this.num(dobj, 'punch_num') / 22);
    put(this.obj(dobj, 'item') ? 1 : 0);
    put(this.obj(dobj, 'grab_pointer') ? 1 : 0);
    const timer = name => put(Math.max(-1, Math.min(1, this.num(dobj, name) / 10)));
    timer('left_timer'); timer('right_timer');
    timer('up_timer'); timer('down_timer');
    put(this.num(dobj, 'dashing_timer') / 30);
    const lt = labelTable(d.sprite)[d.currentFrame];
    for (const name of DUDE_LABELS) put(lt && lt[0] === name ? 1 : 0);
    put(lt ? (d.currentFrame - lt[1]) / 30 : 0);
    // Enemies: nearest living first, then the rest by distance.
    const rows = enemies.map(c => {
      const ex = this.num(c.obj, 'x'), ey = this.num(c.obj, 'y');
      return { c, ex, ey, alive: vm.getProp(c.obj, 'alive') === true, dist: Math.abs(ex - x) + 2 * Math.abs(ey - y) };
    }).sort((a, b) => (b.alive - a.alive) || (a.dist - b.dist) || (a.c.uid - b.c.uid));
    for (let s = 0; s < ENEMY_SLOTS; s++) {
      const r = rows[s];
      if (!r) { k += ENEMY_FEATURES; continue; }
      const eo = r.c.obj;
      const hmax = Math.max(1, this.num(eo, 'health_max'));
      const name = this.num(eo, 'name');
      put(1); put((r.ex - x) / 400); put((r.ey - y) / 200); put(r.dist / 600);
      put(this.num(eo, 'health') / hmax); put(this.num(eo, 'health') / 200); put(r.alive ? 1 : 0);
      put(r.c.scaleX() > 0 ? 1 : -1);
      for (const f of ['nohit', 'falling', 'onground', 'atv']) put(this.flag(eo, f));
      const grab = this.obj(dobj, 'grab_pointer');
      put(grab && grab === eo ? 1 : 0);
      put(this.obj(eo, 'item') ? 1 : 0);
      put(name === 100 ? 1 : 0); put(name === 101 ? 1 : 0);
      put(this.num(eo, 'kid_type') / 5);
      const el = labelTable(r.c.sprite)[r.c.currentFrame];
      const gi = el ? ENEMY_GROUPS[el[0]] : undefined;
      for (let i = 0; i < 10; i++) put(gi === i ? 1 : 0);
    }
    // Throwable/usable objects
    const objects = [];
    const count = Math.floor(this.num(go, 'object_index'));
    for (let i = 1; i <= count; i++) {
      const ob = this.obj(go, 'object' + i);
      if (!ob || !ob.native || !ob.native.dobj || ob.native.dobj.removed || vm.getProp(ob, 'active') !== true) continue;
      const ox = this.num(ob, 'x'), oy = this.num(ob, 'y');
      objects.push({ ob, ox, oy, dist: Math.abs(ox - x) + 2 * Math.abs(oy - y), i });
    }
    objects.sort((a, b) => a.dist - b.dist || a.i - b.i);
    for (let s = 0; s < OBJECT_SLOTS; s++) {
      const r = objects[s];
      if (!r) { k += OBJECT_FEATURES; continue; }
      const owner = this.obj(r.ob, 'owner');
      put(1); put((r.ox - x) / 400); put((r.oy - y) / 200);
      put(owner && owner === dobj ? 1 : 0); put(owner && owner !== dobj ? 1 : 0);
      put(this.num(r.ob, 'object_type') / 10);
    }
    if (k !== OBSERVATION_DIM) throw new Error('observation size ' + k);
    return o;
  }
}

module.exports = { DadGame, ACTIONS, OBSERVATION_DIM, STATS, REWARD, DUDE_LABELS, ENEMY_GROUPS };
