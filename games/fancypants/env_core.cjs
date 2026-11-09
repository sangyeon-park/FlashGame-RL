'use strict';
// The Fancy Pants Adventures (World 1) MDP on the headless engine: observation, 18 key
// combinations, reward. The game itself is the unmodified SWF (harness variant 'env' only presses
// the preloader's play button); every episode walks the real menus into timed Level 1 with a fixed
// key script, so a Ruffle replay of the logged keys reproduces it.
const path = require('path');
const { parseSwf } = require('./engine/swf.cjs');
const { Player } = require('./engine/player.cjs');
const F = require('./engine/flash.cjs');
const shapeGeom = require('./engine/shape.cjs');
const nav = require('./nav.cjs');
const { build, KEY_BITS } = require('./harness.cjs');

const ORIGINAL = path.join(__dirname, 'assets', 'FancyPants.swf');

// Key mask bits: left=1, up=2, right=4, down=8, S (jump)=16.
const L = 1, U = 2, R = 4, D = 8, S = 16;
const ACTIONS = [];
for (const h of [0, L, R]) for (const v of [0, U, D]) for (const j of [0, S]) ACTIONS.push(h | v | j);

// Title -> Menus2 door, then the timed "start game" door into Level 1 (input tick ranges).
const MENU_SCRIPT = [[165, 173, R], [190, 196, U], [257, 267, R], [285, 295, U]];
const MENU_TICKS = 1200;

// Areas along the World 1 route; rank orders them, exits are the doors/pipes/boxes that lead on
// (positions of the InteractLayer objects whose `worm` names the next area). `route` areas measure
// progress by route distance (nav.cjs) to the exits, the others by straight-line distance. Level 1's
// box (GetInBox -> Bonus3) is left out: Bonus3's door lies outside its collision layers and was
// never reached, while Door2 -> Bonus2 -> Level2 was followed through in the engine.
const AREAS = {
  // The ledge left of the exit room's wall (7292, -1138) has no run-up: the engine cannot climb that
  // wall, nor jump up through the long platform above; the way on is back left through the gap in
  // the platform near x 6,930 (fancypants_port_20261102.md 9.1, 12).
  Level1: { rank: 0, exits: [[7536.1, -1030.25]], route: true, noClimb: [[6970, -1280, 7340, -1020]] },
  Bonus1: { rank: 0, exits: [[493.9, -3.65]] },
  // Bonus2's door is on top of the middle pillar. Neither the outer left wall nor the pillar's faces
  // can be climbed from the floor; the way up is through the tunnel under the pillar, the ledge on the
  // right wall, the moving block (not rasterized) and the lower right platform, then up the pillar's
  // right face (a Go-Explore search in the engine, fancypants_port_20261102.md 12.3). That face cannot
  // be climbed below the lower right platform either, nor that platform jumped through from the moving
  // block (its top is 126 px below); the way onto it is up at its right end by the right wall, and the
  // run up the face starts from there (12.6).
  Bonus2: { rank: 1, exits: [[277.35, -599.65]], route: true, noClimb: [[-160, -800, 140, 208], [400, 40, 480, 220], [400, -180, 720, 40]] },
  Bonus3: { rank: 0, exits: [[800.75, 2006.6]] },
  // Level 2: the right face of the wall at x 3,080 above the platform at y -2,151 cannot be climbed, even
  // running the platform's length (the top of a jump there is y -2,265). The way up is two springs the
  // raster does not show, at (3,673, -2,152) and (2,843, -2,604); the routes are their arcs recorded in a
  // Go-Explore run, downstream spring first (fancypants_port_20261102.md 12.7).
  Level2: {
    rank: 2, exits: [[3621.65, -4499.5]], route: true, noClimb: [[3080, -2480, 3112, -2170]],
    routes: [[[2843, -2604], [2852, -2778], [2894, -2990], [2958, -3138]], [[3673, -2152], [3679, -2300], [3703, -2480], [3751, -2648]]],
  },
  Bonus5: { rank: 2, exits: [[3369, -577]] },
  Bonus6: { rank: 2, exits: [[3369, -577]] },
  Bonus7: { rank: 2, exits: [[400.7, 1.15]] },
  Bonus4: { rank: 3, exits: [[3369.4, -576.6]], route: true },
  Level3: { rank: 4, exits: [[7588.65, -16.95]], route: true },
  Bonus8: { rank: 4, exits: [[126.25, 2.95]] },
  Bonus9: { rank: 5, exits: [] },
};
const AREA_NAMES = Object.keys(AREAS);
const SUCCESS_RANK = 6;

const CHAR_LABELS = ['ridle', 'rwalk', 'backpeddle', 'rrun', 'rslow', 'slide', 'jump', 'land', 'frontslam', 'fsgetup', 'duck',
  'fsroll', 'wallstop', 'baddieland', 'frontslide', 'doorin', 'getinbox', 'walljump', 'edge', 'spirit', 'die', 'null', 'pullsword'];
const BADDIE_TYPES = ['Spider', 'Mouse', 'Bird', 'Penguin'];
const LAYERS = ['tehground', 'tehwallz', 'tehplatformz'];
const CELL = 32, GRID_W = 21, GRID_H = 15, SUB = 8;
const BADDIE_SLOTS = 8, BADDIE_FEATURES = 6 + BADDIE_TYPES.length;
const MOVER_SLOTS = 4, MOVER_FEATURES = 5;
// Route-distance probes: 8 directions at 2 radii around Char (px).
const PROBE_RADII = [64, 192];
const PROBE_DIRS = Array.from({ length: 8 }, (_, k) => [Math.cos(k * Math.PI / 4), Math.sin(k * Math.PI / 4)]);
const GLOBAL_FEATURES = AREA_NAMES.length + 1 + 12 + 1 + PROBE_RADII.length * PROBE_DIRS.length;
const CHAR_FEATURES = 16 + CHAR_LABELS.length + 1;
const GRID_FEATURES = LAYERS.length * GRID_W * GRID_H;
const OBSERVATION_DIM = GLOBAL_FEATURES + CHAR_FEATURES + BADDIE_SLOTS * BADDIE_FEATURES + MOVER_SLOTS * MOVER_FEATURES + GRID_FEATURES;
const STATS = ['reward', 'terminated', 'truncated', 'steps', 'episode_return', 'progress', 'score', 'success',
  'rank', 'lives', 'frames', 'health'];

const REWARD = { approach: 0.001, area: 1.0, boss_hit: 1.0, cell: 0.01, cell_count: 0.05, clear: 5.0, damage: 0.01, life: 1.0, game_over: 1.0, step: 0.0005 };
// Reward modes. 'route': approach = potential difference of the route distance (nav.cjs), and the
// observation shows that distance and its probes. 'explore': no route distance anywhere (it is a
// hand-built reachability model and is wrong before Level 1's exit wall); instead +cell for each
// NOVELTY_CELL px cell of an area first entered in the episode, and the route features read 0.
// 'route_explore': both rewards, and the observation of 'route'.
// 'route_count': as 'route_explore', but a cell first entered in the episode pays cell_count / sqrt(n),
// n = episodes in this worker process that entered it so far (count-based exploration bonus).
const REWARD_MODES = ['route', 'explore', 'route_explore', 'route_count'];
const cellCounts = new Map();  // per process, shared by its games
const NOVELTY_CELL = 64;
// approach is potential-based: approach * (previous distance - current distance) within an area, every
// frame, so moving away costs what moving closer earned and any closed path sums to zero. Distances are
// taken at the last frame the character had a finite one (mid-air off the route field it has none).
// An episode is truncated after STALL_STEPS decisions without a new best distance (by STALL_PX) in the
// area, a new area or a boss hit; 0 disables it.
const STALL_STEPS = 450;
const STALL_PX = 16;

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

// ------------------------------------------------------------------ static terrain rasters
// Occupancy of each collision layer at SUB px, rasterised once per area from the same shape
// hit test the game uses (static children only; moving walls/platforms are separate features).
const rasterCache = new Map();
function leafShapes(clip, m, out) {
  for (const child of clip.renderList) {
    if (child.clipDepth > 0 || (child.name && /^moving/i.test(child.name))) continue;
    const cm = F.matMul(m, child.matrix);
    if (child.renderList) leafShapes(child, cm, out);
    else if (child.character && child.character.type === 'shape') {
      const c = child.character;
      if (!c.geometry) c.geometry = shapeGeom.parseShape(c.body, c.version);
      const inv = F.matInverse(cm);
      const b = F.matRect(cm, c.bounds);
      if (inv && b) out.push({ geometry: c.geometry, inv, b });
    }
  }
  return out;
}
function rasterize(root, area) {
  if (rasterCache.has(area)) return rasterCache.get(area);
  const layers = LAYERS.map(name => {
    const clip = root.childByName(name);
    return clip && !clip.removed ? leafShapes(clip, clip.matrix, []) : [];
  });
  let box = null;
  for (const leaves of layers) for (const l of leaves) box = F.rectUnion(box, l.b);
  const r = { x0: 0, y0: 0, w: 1, h: 1, sub: SUB, grids: layers.map(() => new Uint8Array(1)) };
  if (box) {
    r.x0 = Math.floor(box.xMin / 20 / SUB) * SUB; r.y0 = Math.floor(box.yMin / 20 / SUB) * SUB;
    r.w = Math.ceil((box.xMax / 20 - r.x0) / SUB) + 1; r.h = Math.ceil((box.yMax / 20 - r.y0) / SUB) + 1;
    r.grids = layers.map(leaves => {
      const g = new Uint8Array(r.w * r.h);
      for (const l of leaves) {
        const cx0 = Math.max(0, Math.floor((l.b.xMin / 20 - r.x0) / SUB)), cx1 = Math.min(r.w - 1, Math.ceil((l.b.xMax / 20 - r.x0) / SUB));
        const cy0 = Math.max(0, Math.floor((l.b.yMin / 20 - r.y0) / SUB)), cy1 = Math.min(r.h - 1, Math.ceil((l.b.yMax / 20 - r.y0) / SUB));
        for (let cy = cy0; cy <= cy1; cy++) for (let cx = cx0; cx <= cx1; cx++) {
          const i = cy * r.w + cx;
          if (g[i]) continue;
          const px = (r.x0 + cx * SUB + SUB / 2) * 20, py = (r.y0 + cy * SUB + SUB / 2) * 20;
          if (px < l.b.xMin || px > l.b.xMax || py < l.b.yMin || py > l.b.yMax) continue;
          const [lx, ly] = F.matPoint(l.inv, px, py);
          if (shapeGeom.shapeHitTest(l.geometry, lx, ly, l.inv)) g[i] = 1;
        }
      }
      return g;
    });
  }
  rasterCache.set(area, r);
  return r;
}
const fieldCache = new Map();
function routeField(root, area) {
  if (!fieldCache.has(area)) {
    const a = AREAS[area];
    fieldCache.set(area, a && a.route ? nav.buildField(rasterize(root, area), a.exits, a.routes, a.noClimb) : null);
  }
  return fieldCache.get(area);
}

class FancyGame {
  constructor({ seed = 1, maxSteps = 9000, actionRepeat = 2, logMasks = false, stallSteps = STALL_STEPS, rewardMode = 'route' } = {}) {
    if (!REWARD_MODES.includes(rewardMode)) throw new Error('rewardMode must be one of ' + REWARD_MODES);
    this.rewardMode = rewardMode;
    this.maxSteps = maxSteps;
    this.stallSteps = stallSteps;
    this.actionRepeat = actionRepeat;
    this.logMasks = logMasks;
    this.reset(seed);
  }
  num(o, name) { const v = this.vm.getProp(o, name); return typeof v === 'number' && Number.isFinite(v) ? v : 0; }
  rootNum(name) { return this.num(this.player.root.obj, name); }
  area() { const v = this.vm.getProp(this.player.root.obj, 'LevelLoaded'); return typeof v === 'string' ? v : ''; }
  child(name) { const c = this.player.root.childByName(name); return c && !c.removed ? c : null; }
  // `seed` is the episode's Ruffle clock in ms; Ruffle seeds random() with (ms * 1000) as u32.
  reset(seed) {
    const { swf, length } = envSwf();
    this.seed = seed >>> 0 || 1;
    let rng = Number((BigInt(this.seed) * 1000n) & 0xffffffffn);
    if (!rng) rng = 1000;
    this.player = new Player(swf, { seed: rng, swfBytes: length });
    this.vm = this.player.vm;
    this.frames = 0;
    this.maskLog = this.logMasks ? [0] : null;
    for (let t = 0; t < MENU_TICKS && this.area() !== 'Level1'; t++) {
      const tick = this.tick();
      let mask = 0;
      for (const [a, b, m] of MENU_SCRIPT) if (tick >= a && tick < b) mask = m;
      this.frame(mask);
    }
    if (this.area() !== 'Level1' || !this.child('Char')) throw new Error('menu script did not reach Level 1');
    this.steps = 0;
    this.episodeReturn = 0;
    this.done = false;
    this.success = false;
    this.gameOver = false;
    this.halted = false;
    this.squiggles = 0;
    this.maxRank = 0;
    this.best = new Map();
    this.cells = new Set();
    this.snapshot = this.measure();
    this.visit(this.snapshot);
    this.updateBest(this.snapshot);
    this.potential = this.snapshot.dist;
    this.stallArea = this.snapshot.area;
    this.stallBest = this.best.get(this.snapshot.area);
    this.sinceProgress = 0;
    this.stalled = false;
    return this.observation();
  }
  tick() {
    const g = this.vm.globals;
    return this.vm.getProp(g, 'rlStarted') === true ? this.vm.getProp(g, 'rlTick') + 1 : 0;
  }
  frame(mask) {
    const p = this.player;
    if (this.maskLog) this.maskLog[this.tick()] = mask;
    p.keys.clear();
    for (const [code, bit] of KEY_BITS) if (mask & (1 << bit)) p.keys.add(code);
    p.runFrame();
    this.frames++;
  }
  baddies() {
    const b = this.child('BLayer');
    if (!b) return [];
    const out = [];
    for (let i = 0; i < 20; i++) {
      const c = b.childByName('Baddie' + i);
      if (c && !c.removed && c.obj) out.push(c);
    }
    return out;
  }
  baddieType(id) { return BADDIE_TYPES.findIndex(t => this.player.exports.get(t.toLowerCase()) === id); }
  penguin() { return this.area() === 'Bonus9' ? this.baddies().find(c => c.sprite && this.baddieType(c.sprite.id) === 3) || null : null; }
  measure() {
    const area = this.area(), ch = this.child('Char');
    const m = { area, health: this.rootNum('Health'), lives: this.rootNum('Lives'), squiggles: this.rootNum('Squiggles'),
      x: 0, y: 0, dist: Infinity, penguinHealth: 0, penguinFrame: 0, dying: false };
    if (ch) {
      m.x = ch.matrix.tx / 20; m.y = ch.matrix.ty / 20;
      m.dying = ch.currentFrame >= 20 && ch.currentFrame <= 21;
      const a = AREAS[area];
      if (a && a.route) m.dist = nav.distanceAt(routeField(this.player.root, area), m.x, m.y);
      else if (a) for (const [ex, ey] of a.exits) m.dist = Math.min(m.dist, Math.hypot(ex - m.x, ey - m.y));
    }
    const p = this.penguin();
    if (p) { m.penguinHealth = this.num(p.obj, 'Health'); m.penguinFrame = p.currentFrame; }
    return m;
  }
  updateBest(m) {
    if (!Number.isFinite(m.dist)) return 0;
    const prev = this.best.get(m.area);
    if (prev === undefined) { this.best.set(m.area, m.dist); return 0; }
    if (m.dist < prev) { this.best.set(m.area, m.dist); return prev - m.dist; }
    return 0;
  }
  // True when the character enters a novelty cell for the first time this episode.
  visit(m) {
    if (!this.child('Char')) return false;
    const key = m.area + ':' + Math.floor(m.x / NOVELTY_CELL) + ':' + Math.floor(m.y / NOVELTY_CELL);
    if (this.cells.has(key)) return false;
    this.cells.add(key);
    this.lastCell = key;
    return true;
  }
  step(action) {
    if (this.done) throw new Error('step after episode end');
    const mask = ACTIONS[action];
    if (mask === undefined) throw new Error('action must be 0..' + (ACTIONS.length - 1));
    let reward = 0, ended = false, novel = false;
    const explore = this.rewardMode !== 'route', route = this.rewardMode !== 'explore';
    for (let r = 0; r < this.actionRepeat && !ended; r++) {
      this.frame(mask);
      const now = this.measure(), was = this.snapshot;
      const a = AREAS[now.area];
      if (a && a.rank > this.maxRank) { reward += REWARD.area * (a.rank - this.maxRank); this.maxRank = a.rank; }
      this.updateBest(now);
      if (explore && this.visit(now)) {
        novel = true;
        if (this.rewardMode !== 'route_count') reward += REWARD.cell;
        else {
          const key = this.lastCell, n = (cellCounts.get(key) || 0) + 1;
          cellCounts.set(key, n);
          reward += REWARD.cell_count / Math.sqrt(n);
        }
      }
      if (route && now.area !== was.area) this.potential = now.dist;
      else if (route && Number.isFinite(now.dist)) {
        if (Number.isFinite(this.potential)) reward += REWARD.approach * (this.potential - now.dist);
        this.potential = now.dist;
      }
      const hit = now.area === 'Bonus9' && was.area === 'Bonus9' ? Math.max(0, was.penguinHealth - now.penguinHealth) : 0;
      reward += REWARD.boss_hit * hit;
      if (hit > 0) this.sinceProgress = -1;
      if (now.area === was.area) reward -= REWARD.damage * Math.max(0, was.health - now.health);
      if (now.lives < was.lives) reward -= REWARD.life * (was.lives - now.lives);
      this.squiggles += Math.max(0, now.squiggles - was.squiggles);
      this.snapshot = now;
      if (now.area === 'Bonus9' && now.penguinFrame >= 140) {
        this.success = true; ended = true; reward += REWARD.clear; this.maxRank = SUCCESS_RANK;
      } else if (now.area === 'Menus7') { this.gameOver = true; ended = true; reward -= REWARD.game_over; }
      else if (this.player.halted) {
        // A script ran into an endless loop: Ruffle halts AVM1 there and the game never moves again.
        this.halted = true; this.gameOver = true; ended = true; reward -= REWARD.game_over;
      }
    }
    reward -= REWARD.step;
    this.steps++;
    this.episodeReturn += reward;
    const area = this.snapshot.area, best = this.best.get(area);
    if (area !== this.stallArea || (novel || (route && best < this.stallBest - STALL_PX)) || this.sinceProgress < 0) {
      this.stallArea = area; this.stallBest = best; this.sinceProgress = 0;
    } else this.sinceProgress++;
    this.stalled = !ended && this.stallSteps > 0 && this.sinceProgress >= this.stallSteps;
    this.done = ended || this.stalled || this.steps >= this.maxSteps;
    return { reward, terminated: ended, truncated: !ended && this.done };
  }
  progress() {
    const s = this.snapshot, a = AREAS[s.area];
    if (this.success) return SUCCESS_RANK;
    let frac = 0;
    if (a && a.rank === this.maxRank && Number.isFinite(s.dist)) frac = 1 / (1 + this.best.get(s.area) / 1000);
    if (s.area === 'Bonus9') frac = (3 - s.penguinHealth) / 3;
    return this.maxRank + Math.min(0.99, frac);
  }
  stats(reward) {
    const s = new Float32Array(STATS.length);
    const truncated = this.done && !this.success && !this.gameOver;
    s[0] = reward; s[1] = this.done && !truncated ? 1 : 0; s[2] = truncated ? 1 : 0;
    s[3] = this.steps; s[4] = this.episodeReturn; s[5] = this.progress();
    s[6] = this.squiggles; s[7] = this.success ? 1 : 0; s[8] = this.maxRank; s[9] = this.snapshot.lives;
    s[10] = this.frames; s[11] = this.snapshot.health;
    return s;
  }

  observation() {
    const o = new Float32Array(OBSERVATION_DIM);
    const ch = this.child('Char');
    let k = 0;
    const put = v => { o[k++] = Number.isFinite(v) ? Math.max(-10, Math.min(10, v)) : 0; };
    const s = this.snapshot, area = s.area, a = AREAS[area];
    // Global
    for (const name of AREA_NAMES) put(area === name ? 1 : 0);
    put(a ? 0 : 1);
    put(this.maxRank / SUCCESS_RANK); put(s.lives / 5); put(s.health / 100); put(this.steps / this.maxSteps);
    let tx = 0, ty = 0, td = 0;
    if (a && a.exits.length && ch) {
      let best = null;
      for (const [ex, ey] of a.exits) { const d = Math.hypot(ex - s.x, ey - s.y); if (!best || d < best[2]) best = [ex - s.x, ey - s.y, d]; }
      [tx, ty, td] = best;
    }
    put(tx / 1000); put(ty / 1000); put(td / 3000); put(td > 0 ? tx / td : 0); put(td > 0 ? ty / td : 0);
    put(s.penguinHealth / 3); put(s.penguinFrame / 142);
    put(Math.min(1, this.rootNum('frameCounter') / 18000));
    // Route distance and how it changes a short step away in each direction (-1: closer).
    const field = ch && a && a.route && this.rewardMode !== 'explore' ? routeField(this.player.root, area) : null;
    put(field && Number.isFinite(s.dist) ? s.dist / 10000 : 0);
    for (const radius of PROBE_RADII) for (const [dx, dy] of PROBE_DIRS) {
      const d = field && Number.isFinite(s.dist) ? nav.distanceAt(field, s.x + dx * radius, s.y + dy * radius) : NaN;
      put(Number.isFinite(d) ? Math.max(-1, Math.min(1, (d - s.dist) / radius)) : (field ? 1 : 0));
    }
    if (!ch) { if (k + CHAR_FEATURES + BADDIE_SLOTS * BADDIE_FEATURES + MOVER_SLOTS * MOVER_FEATURES + GRID_FEATURES !== OBSERVATION_DIM) throw new Error('obs size'); return o; }
    // Char
    const co = ch.obj, rot = ch.rotation() * Math.PI / 180;
    put(s.x / 4000); put(s.y / 2000);
    put(this.num(co, 'moveRL') / 20); put(this.num(co, 'moveUD') / 20);
    put(Math.sin(rot)); put(Math.cos(rot)); put(ch.scaleX() / 100);
    put(ch.cx.am < 256 ? 1 : 0); put(ch.cx.am / 256);
    put(this.vm.getProp(co, 'SisDown') === true ? 1 : 0);
    put(this.num(co, 'OnPlatNum') > 0 ? 1 : 0);
    put(this.vm.getProp(co, 'hurting') === true ? 1 : 0);
    put(this.vm.getProp(co, 'yerdown') === true ? 1 : 0);
    put(this.num(co, 'FloatUp') / 10);
    put(this.num(co, 'jumprot') / 180);
    put(this.vm.getProp(this.player.root.obj, 'CanWallJump') === true ? 1 : 0);
    const lt = labelTable(ch.sprite)[ch.currentFrame];
    for (const name of CHAR_LABELS) put(lt && lt[0] === name ? 1 : 0);
    put(lt ? (ch.currentFrame - lt[1]) / 10 : 0);
    // Baddies: nearest first.
    const rows = this.baddies().map(c => {
      const bx = c.matrix.tx / 20, by = c.matrix.ty / 20;
      return { c, bx, by, dist: Math.hypot(bx - s.x, by - s.y) };
    }).sort((p, q) => p.dist - q.dist || p.c.uid - q.c.uid);
    for (let i = 0; i < BADDIE_SLOTS; i++) {
      const r = rows[i];
      if (!r) { k += BADDIE_FEATURES; continue; }
      const bo = r.c.obj;
      put(1); put((r.bx - s.x) / 400); put((r.by - s.y) / 400);
      put(this.num(bo, 'moveRL') / 10); put(this.num(bo, 'moveUD') / 10);
      put(r.c.currentFrame < 10 ? 1 : 0);
      const type = r.c.sprite ? this.baddieType(r.c.sprite.id) : -1;
      for (let t = 0; t < BADDIE_TYPES.length; t++) put(type === t ? 1 : 0);
    }
    // Moving walls/platforms and jump pads (world-bounds centres relative to Char).
    const movers = [];
    const scan = (clip, re) => { if (clip) for (const c of clip.renderList) if (c.name && re.test(c.name) && !c.removed) movers.push(c); };
    for (const layer of LAYERS) scan(this.child(layer), /^moving/i);
    scan(this.child('BLayer'), /^JumpPad/);
    const rootInv = F.matInverse(this.player.root.localToGlobalMatrix());
    const mrows = movers.map(c => {
      const b = F.matRect(rootInv, c.worldBounds());
      if (!b) return null;
      const mx = (b.xMin + b.xMax) / 40, my = (b.yMin + b.yMax) / 40;
      return { mx, my, w: (b.xMax - b.xMin) / 20, h: (b.yMax - b.yMin) / 20, pad: /^JumpPad/.test(c.name), dist: Math.hypot(mx - s.x, my - s.y) };
    }).filter(Boolean).sort((p, q) => p.dist - q.dist);
    for (let i = 0; i < MOVER_SLOTS; i++) {
      const r = mrows[i];
      if (!r) { k += MOVER_FEATURES; continue; }
      put((r.mx - s.x) / 400); put((r.my - s.y) / 400); put(r.w / 400); put(r.h / 400); put(r.pad ? 1 : 0);
    }
    // Terrain around Char: CELL px cells, a cell is solid if any SUB px sample in it is.
    const ras = rasterize(this.player.root, area);
    const per = CELL / SUB;
    const gx0 = Math.floor((s.x - ras.x0) / SUB) - Math.floor(GRID_W / 2) * per - per / 2;
    const gy0 = Math.floor((s.y - ras.y0) / SUB) - Math.floor(GRID_H / 2) * per - per / 2 - per;
    for (const g of ras.grids) {
      for (let cy = 0; cy < GRID_H; cy++) for (let cx = 0; cx < GRID_W; cx++) {
        let hit = 0;
        for (let sy = 0; sy < per && !hit; sy++) {
          const y = gy0 + cy * per + sy;
          if (y < 0 || y >= ras.h) continue;
          for (let sx = 0; sx < per; sx++) {
            const x = gx0 + cx * per + sx;
            if (x >= 0 && x < ras.w && g[y * ras.w + x]) { hit = 1; break; }
          }
        }
        o[k++] = hit;
      }
    }
    if (k !== OBSERVATION_DIM) throw new Error('observation size ' + k + ' != ' + OBSERVATION_DIM);
    return o;
  }
}

module.exports = { FancyGame, ACTIONS, OBSERVATION_DIM, STATS, REWARD, REWARD_MODES, NOVELTY_CELL, STALL_STEPS, AREAS, MENU_SCRIPT, CHAR_LABELS, rasterize, routeField };
