'use strict';
// Route distance to an area's exits on the SUB px terrain raster, for reward shaping and
// observation only (the game never sees it). Euclidean distance to a door is misleading in this
// game: Level 1's box exit sits right above a wall the character cannot climb, and the real way
// round is a momentum loop. The field is a reverse breadth-first search over a platformer
// reachability model:
//   - ground and walls are solid; one-way platforms are passable and support the character;
//   - a free cell is "supported" when a support lies at most HMAX cells straight below it, or a
//     wall within WALL_REACH cells (running into a wall climbs it), except inside the given
//     no-climb boxes: walls with no run-up, which the engine cannot climb, and platforms that
//     cannot be jumped through from below (a character inside one is on its way back down, so its
//     cells take the distance of the cells below them);
//   - sideways moves need a supported cell, falling (straight or diagonal) is always allowed and
//     climbing needs the cell above to be supported.
// Momentum sections the model cannot express (loops) are given as routes: polylines recorded from
// an engine run; their cells inherit the distance at the route's end plus the remaining arc length.
const HMAX = 20;
const WALL_REACH = 3;
const JUMP_REACH = 40;
const PIPE_MAX = 20;
const HUG = 2;
const ROUTE_RADIUS = 6;
const EXIT_RADIUS = 4;
const INF = 0x3fffffff;

function buildField(ras, exits, routes = [], noClimb = []) {
  const { w, h, x0, y0, sub } = ras;
  const [ground, walls, plats] = ras.grids;
  const n = w * h;
  const solid = new Uint8Array(n);
  for (let i = 0; i < n; i++) solid[i] = ground[i] | walls[i];
  const boxed = new Uint8Array(n);
  for (const [ax, ay, bx, by] of noClimb)
    for (let y = Math.max(0, Math.ceil((ay - y0) / sub)); y < h && y0 + y * sub <= by; y++)
      for (let x = Math.max(0, Math.ceil((ax - x0) / sub)); x < w && x0 + x * sub <= bx; x++) boxed[y * w + x] = 1;
  // Cells above the nearest support below (INF when nothing is below).
  const up = new Int32Array(n).fill(INF);
  for (let x = 0; x < w; x++) {
    let run = INF;
    for (let y = h - 1; y >= 0; y--) {
      const i = y * w + x;
      if (solid[i]) { run = 0; continue; }
      if (plats[i]) { up[i] = 0; run = 0; continue; }
      if (run !== INF) run++;
      up[i] = run;
    }
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (solid[i] || !up[i]) continue;
    if (boxed[i]) continue;
    for (let dy = -WALL_REACH; dy <= WALL_REACH && up[i]; dy++) for (let dx = -WALL_REACH; dx <= WALL_REACH; dx++) {
      const X = x + dx, Y = y + dy;
      if (X >= 0 && Y >= 0 && X < w && Y < h && walls[Y * w + X]) { up[i] = 0; break; }
    }
  }
  // Ramps and quarter pipes: running up a curved ground face that meets the floor. Flood from
  // cells standing on ground along cells hugging ground (8-neighbourhood) for PIPE_MAX steps.
  if (PIPE_MAX > 0) {
    const hug = i => {
      const x = i % w;
      for (let dx = -HUG; dx <= HUG; dx++) {
        const X = x + dx;
        if (X < 0 || X >= w) continue;
        for (let dy = -HUG; dy <= HUG; dy++) {
          const j = i + dy * w + dx;
          if (j >= 0 && j < n && ground[j]) return true;
        }
      }
      return false;
    };
    const steps = new Int32Array(n).fill(-1);
    let frontier = [];
    for (let i = w; i < n - w; i++) if (!solid[i] && ground[i + w]) { steps[i] = 0; frontier.push(i); }
    for (let s = 1; s <= PIPE_MAX && frontier.length; s++) {
      const next = [];
      for (const i of frontier) {
        const x = i % w;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue;
          const X = x + dx, j = i + dy * w + dx;
          if (X < 0 || X >= w || j < 0 || j >= n || solid[j] || steps[j] >= 0 || !hug(j)) continue;
          steps[j] = s; next.push(j);
        }
      }
      frontier = next;
    }
    for (let i = 0; i < n; i++) if (steps[i] >= 0) up[i] = 0;
  }
  // Sideways moves: within JUMP_REACH cells (same row, not through solid) of a supported cell.
  const side = new Uint8Array(n);
  for (let y = 0; y < h; y++) {
    for (const [start, end, step] of [[0, w, 1], [w - 1, -1, -1]]) {
      let last = INF;
      for (let x = start; x !== end; x += step) {
        const i = y * w + x;
        if (solid[i]) { last = INF; continue; }
        if (up[i] <= HMAX) last = 0; else if (last !== INF) last++;
        if (last <= JUMP_REACH) side[i] = 1;
      }
    }
  }
  const dist = new Int32Array(n).fill(INF);
  const buckets = [];
  const push = (i, d) => {
    if (d >= dist[i]) return;
    dist[i] = d;
    (buckets[d] || (buckets[d] = [])).push(i);
  };
  const cell = (px, py) => [Math.floor((px - x0) / sub), Math.floor((py - y0) / sub)];
  const seed = (px, py, radius, d) => {
    const [cx, cy] = cell(px, py);
    for (let dy = -radius; dy <= radius; dy++) for (let dx = -radius; dx <= radius; dx++) {
      const x = cx + dx, y = cy + dy;
      if (x >= 0 && y >= 0 && x < w && y < h && !solid[y * w + x]) push(y * w + x, d);
    }
  };
  // Predecessors a of b: a reaches b by a sideways step, a fall or a climb.
  const ceiling = i => boxed[i] && plats[i];
  const run = () => {
    for (let d = 0; d < buckets.length; d++) {
      const b = buckets[d];
      if (!b) continue;
      buckets[d] = null;
      for (let k = 0; k < b.length; k++) {
        const bi = b[k];
        if (dist[bi] !== d) continue;
        const bx = bi % w, by = (bi - bx) / w;
        if (bx > 0 && side[bi - 1] && !solid[bi - 1] && !ceiling(bi - 1)) push(bi - 1, d + 1);
        if (bx < w - 1 && side[bi + 1] && !solid[bi + 1] && !ceiling(bi + 1)) push(bi + 1, d + 1);
        if (by > 0) {
          const a = bi - w;
          if (!solid[a]) push(a, d + 1);
          if (bx > 0 && !solid[a - 1]) push(a - 1, d + 1);
          if (bx < w - 1 && !solid[a + 1]) push(a + 1, d + 1);
        }
        if (by < h - 1 && up[bi] <= HMAX && !solid[bi + w] && !ceiling(bi) && !ceiling(bi + w)) push(bi + w, d + 1);
      }
    }
  };
  for (const [ex, ey] of exits) seed(ex, ey, EXIT_RADIUS, 0);
  run();
  for (const route of routes) {
    const field = { dist, ras };
    let acc = distanceAt(field, ...route[route.length - 1]);
    if (!Number.isFinite(acc)) continue;
    acc /= sub;
    for (let k = route.length - 1; k >= 0; k--) {
      if (k < route.length - 1) acc += Math.hypot(route[k + 1][0] - route[k][0], route[k + 1][1] - route[k][1]) / sub;
      seed(route[k][0], route[k][1] - sub, ROUTE_RADIUS, Math.round(acc));
    }
    run();
  }
  return { dist, ras };
}

// Route distance in px at a character position (feet), nearest finite cell within 3 cells.
function distanceAt(field, px, py) {
  const { dist, ras } = field;
  const { w, h, x0, y0, sub } = ras;
  const cx = Math.floor((px - x0) / sub), cy = Math.floor((py - sub - y0) / sub);
  let best = INF;
  for (let rad = 0; rad <= 3 && best === INF; rad++)
    for (let dy = -rad; dy <= rad; dy++) for (let dx = -rad; dx <= rad; dx++) {
      const x = cx + dx, y = cy + dy;
      if (x >= 0 && y >= 0 && x < w && y < h && dist[y * w + x] < best) best = dist[y * w + x];
    }
  return best === INF ? Infinity : best * sub;
}

module.exports = { buildField, distanceAt, HMAX, WALL_REACH };
