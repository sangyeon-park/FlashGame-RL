// Differential check: indexed shapeHitTest == record-order shapeHitTestLinear on every shape in the
// SWF at random points inside (and around) each shape's bounds, under a few transforms.
const fs = require('fs');
const path = require('path');
const { parseSwf } = require('./engine/swf.cjs');
const g = require('./engine/shape.cjs');
const swf = parseSwf(fs.readFileSync(path.join(__dirname, 'assets', 'FancyPants.swf')));
let rng = 12345;
const rand = () => ((rng = (Math.imul(rng, 1103515245) + 12345) >>> 0) / 4294967296);
const mats = [{ a: 1, b: 0, c: 0, d: 1, tx: 0, ty: 0 }, { a: 0.05, b: 0, c: 0, d: 0.05, tx: 0, ty: 0 }, { a: 3, b: 0.5, c: -0.5, d: 3, tx: 0, ty: 0 }];
let shapes = 0, tests = 0, hits = 0;
for (const c of Object.values(swf.characters)) {
  if (c.type !== 'shape') continue;
  const geo = g.parseShape(c.body, c.version);
  shapes++;
  const b = c.bounds, w = b.xMax - b.xMin, h = b.yMax - b.yMin;
  for (let i = 0; i < 200; i++) {
    const x = Math.round(b.xMin - 0.1 * w + rand() * 1.2 * w), y = Math.round(b.yMin - 0.1 * h + rand() * 1.2 * h);
    const m = mats[i % mats.length];
    const fast = g.shapeHitTest(geo, x, y, m), ref = g.shapeHitTestLinear(geo, x, y, m);
    tests++; hits += ref;
    if (fast !== ref) { console.log('MISMATCH shape', c.id, x, y, fast, ref); process.exit(1); }
  }
}
console.log(JSON.stringify({ shapes, tests, hits }));
