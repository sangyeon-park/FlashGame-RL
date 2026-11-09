'use strict';
// DefineShape1-4 geometry and the point-in-shape test used by MovieClip.hitTest(x, y, true).
// Parsing follows Ruffle cac5c99 swf/src/read.rs (read_define_shape / read_shape_styles /
// read_shape_record); hit testing follows render/src/shape_utils.rs shape_hit_test.
const libm = require('./libm.cjs');

const fr = Math.fround;
const COEFFICIENT_EPSILON = 0.0000001;

class Bits {
  constructor(buf, pos) { this.buf = buf; this.pos = pos; this.bit = 0; }
  ubits(n) {
    let v = 0;
    for (let i = 0; i < n; i++) {
      const byte = this.buf[this.pos];
      v = v * 2 + ((byte >> (7 - this.bit)) & 1);
      if (++this.bit === 8) { this.bit = 0; this.pos++; }
    }
    return v;
  }
  sbits(n) {
    if (n === 0) return 0;
    const v = this.ubits(n);
    return v >= 2 ** (n - 1) ? v - 2 ** n : v;
  }
  flag() { return this.ubits(1) === 1; }
  // Leave bit mode: a partially read byte is consumed (Ruffle BitReader::reader()).
  bytePos() { return this.bit ? this.pos + 1 : this.pos; }
}

function readRect(buf, pos) {
  const b = new Bits(buf, pos);
  const n = b.ubits(5);
  const r = { xMin: b.sbits(n), xMax: b.sbits(n), yMin: b.sbits(n), yMax: b.sbits(n) };
  return [r, b.bytePos()];
}
function skipMatrix(buf, pos) {
  const b = new Bits(buf, pos);
  if (b.flag()) { const n = b.ubits(5); b.ubits(2 * n); }
  if (b.flag()) { const n = b.ubits(5); b.ubits(2 * n); }
  const n = b.ubits(5); b.ubits(2 * n);
  return b.bytePos();
}
function skipGradient(buf, pos, version) {
  pos = skipMatrix(buf, pos);
  const n = buf[pos++] & 15;
  return pos + n * (version >= 3 ? 5 : 4);
}
function skipFillStyle(buf, pos, version) {
  const type = buf[pos++];
  if (type === 0x00) return pos + (version >= 3 ? 4 : 3);
  if (type === 0x10 || type === 0x12) return skipGradient(buf, pos, version);
  if (type === 0x13) return skipGradient(buf, pos, version) + 2;
  if (type >= 0x40 && type <= 0x43) return skipMatrix(buf, pos + 2);
  throw new Error('invalid fill style type ' + type);
}
// Returns [lineWidths, numFillBits, numLineBits, pos]. Only stroke widths matter for hit tests.
function readStyles(buf, pos, version) {
  let n = buf[pos++];
  if (n === 0xff && version >= 2) { n = buf.readUInt16LE(pos); pos += 2; }
  for (let i = 0; i < n; i++) pos = skipFillStyle(buf, pos, version);
  n = buf[pos++];
  if (n === 0xff && version >= 2) { n = buf.readUInt16LE(pos); pos += 2; }
  const widths = [];
  for (let i = 0; i < n; i++) {
    widths.push(buf.readUInt16LE(pos)); pos += 2;
    if (version < 4) { pos += version >= 3 ? 4 : 3; continue; }
    let flags = buf.readUInt16LE(pos); pos += 2;
    if ((flags & 0x30) === 0x30) flags &= ~0x30;
    if ((flags & 0x30) === 0x20) pos += 2;
    pos = flags & 0x08 ? skipFillStyle(buf, pos, version) : pos + 4;
  }
  const bits = buf[pos++];
  return [widths, bits >> 4, bits & 15, pos];
}

// Flatten the records into layers of edges. Edge: [kind, x0, y0, cx, cy, x1, y1, wind, strokeIndex]
// kind 0 = line, 1 = curve; wind is +1 (fill1 only), -1 (fill0 only, reversed) or 0.
function parseShape(body, version) {
  let pos = 2;
  let shapeBounds, edgeBounds, flags = 2;
  [shapeBounds, pos] = readRect(body, pos);
  edgeBounds = shapeBounds;
  if (version >= 4) { [edgeBounds, pos] = readRect(body, pos); flags = body[pos++]; }
  let [widths, fillBits, lineBits, p] = readStyles(body, pos, version);
  const layers = [];
  let layer = { widths, edges: [] };
  layers.push(layer);
  let b = new Bits(body, p);
  let cx = 0, cy = 0, fill0 = false, fill1 = false, stroke = -1;
  for (;;) {
    if (b.flag()) {
      const straight = b.flag();
      const n = b.ubits(4) + 2;
      const wind = fill1 ? (fill0 ? 0 : 1) : (fill0 ? -1 : 0);
      if (straight) {
        const general = b.flag();
        const vertical = !general && b.flag();
        const dx = general || !vertical ? b.sbits(n) : 0;
        const dy = general || vertical ? b.sbits(n) : 0;
        const ex = (cx + dx) | 0, ey = (cy + dy) | 0;
        layer.edges.push([0, cx, cy, 0, 0, ex, ey, wind, stroke]);
        cx = ex; cy = ey;
      } else {
        const kx = (cx + b.sbits(n)) | 0, ky = (cy + b.sbits(n)) | 0;
        const ax = (kx + b.sbits(n)) | 0, ay = (ky + b.sbits(n)) | 0;
        layer.edges.push([1, cx, cy, kx, ky, ax, ay, wind, stroke]);
        cx = ax; cy = ay;
      }
      continue;
    }
    const f = b.ubits(5);
    if (!f) break;
    if (f & 1) { const n = b.ubits(5); cx = b.sbits(n); cy = b.sbits(n); }
    if (f & 2) fill0 = b.ubits(fillBits) > 0;
    if (f & 4) fill1 = b.ubits(fillBits) > 0;
    let lineStyle = null;
    if (f & 8) lineStyle = b.ubits(lineBits);
    if (f & 16) {
      [widths, fillBits, lineBits, p] = readStyles(body, b.bytePos(), version);
      b = new Bits(body, p);
      layer = { widths, edges: [] };
      layers.push(layer);
    }
    // Ruffle resolves the stroke against the line styles current when the record is read.
    if (lineStyle !== null) stroke = lineStyle > 0 && lineStyle - 1 < layer.widths.length ? layer.widths[lineStyle - 1] : -1;
  }
  return { shapeBounds, edgeBounds, nonZero: !!(flags & 4), layers };
}

// ------------------------------------------------------------------ hit test
function strokeMinimumWidth(m) {
  const sx = Math.sqrt(fr(fr(m.a * m.a) + fr(m.b * m.b)));
  const sy = Math.sqrt(fr(fr(m.c * m.c) + fr(m.d * m.d)));
  return 20 * fr(Math.max(fr(sx), fr(sy)));
}
function fillHit(nonZero, w) { return nonZero ? w !== 0 : (w & 1) !== 0; }

// Edges whose y extent cannot contain the point add no winding (windingLine's half-open ranges,
// windingCurve's early exit), so fills only visit one y bucket. Stroked edges are always visited.
const BUCKETS = 32;
function indexLayer(layer) {
  const fills = layer.edges.filter(e => e[8] < 0), strokes = layer.edges.filter(e => e[8] >= 0);
  let y0 = Infinity, y1 = -Infinity;
  const ext = e => (e[0] === 0 ? [Math.min(e[2], e[6]), Math.max(e[2], e[6])] : [Math.min(e[2], e[4], e[6]), Math.max(e[2], e[4], e[6])]);
  for (const e of fills) { const [a, b] = ext(e); y0 = Math.min(y0, a); y1 = Math.max(y1, b); }
  const index = { y0, y1, h: Math.max(1, (y1 - y0) / BUCKETS), buckets: [], strokes };
  for (let i = 0; i < BUCKETS; i++) index.buckets.push([]);
  for (const e of fills) {
    if (e[7] === 0) continue;
    const [a, b] = ext(e);
    const i0 = Math.max(0, Math.floor((a - y0) / index.h)), i1 = Math.min(BUCKETS - 1, Math.floor((b - y0) / index.h));
    for (let i = i0; i <= i1; i++) index.buckets[i].push(e);
  }
  // Keep the original edge order inside each list.
  const order = new Map(layer.edges.map((e, i) => [e, i]));
  for (const list of index.buckets) list.sort((p, q) => order.get(p) - order.get(q));
  layer.index = index;
  return index;
}

function shapeHitTest(shape, px, py, localMatrix) {
  const minWidth = strokeMinimumWidth(localMatrix);
  let winding = 0;
  for (let li = 0; li < shape.layers.length; li++) {
    if (li > 0) {
      if (fillHit(shape.nonZero, winding)) return true;
      winding = 0;
    }
    const layer = shape.layers[li], index = layer.index || indexLayer(layer);
    if (py >= index.y0 && py <= index.y1) {
      for (const e of index.buckets[Math.min(BUCKETS - 1, Math.floor((py - index.y0) / index.h))]) {
        if (e[0] === 0) {
          if (e[7] > 0) winding += windingLine(px, py, e[1], e[2], e[5], e[6]);
          else winding += windingLine(px, py, e[5], e[6], e[1], e[2]);
        } else if (e[7] > 0) winding += windingCurve(px, py, e[1], e[2], e[3], e[4], e[5], e[6]);
        else winding += windingCurve(px, py, e[5], e[6], e[3], e[4], e[1], e[2]);
      }
    }
    if (shapeStrokeHit(index.strokes, px, py, minWidth)) return true;
    winding += strokeEdgeWinding(index.strokes, px, py);
  }
  return fillHit(shape.nonZero, winding);
}

// Stroked edges may also bound fills; their winding is added separately (order does not matter for a sum).
function strokeEdgeWinding(edges, px, py) {
  let winding = 0;
  for (const e of edges) {
    const w = e[7];
    if (!w) continue;
    if (e[0] === 0) winding += w > 0 ? windingLine(px, py, e[1], e[2], e[5], e[6]) : windingLine(px, py, e[5], e[6], e[1], e[2]);
    else winding += w > 0 ? windingCurve(px, py, e[1], e[2], e[3], e[4], e[5], e[6]) : windingCurve(px, py, e[5], e[6], e[3], e[4], e[1], e[2]);
  }
  return winding;
}
function shapeStrokeHit(edges, px, py, minWidth) {
  for (const e of edges) {
    const sw = 0.5 * Math.max(e[8], minWidth);
    if (e[0] === 0 ? hitStroke(px, py, e[1], e[2], e[5], e[6], sw, sw * sw) : hitStrokeCurve(px, py, e[1], e[2], e[3], e[4], e[5], e[6], sw, sw * sw)) return true;
  }
  return false;
}

// Reference implementation (record order, no index); kept for tests.
function shapeHitTestLinear(shape, px, py, localMatrix) {
  const minWidth = strokeMinimumWidth(localMatrix);
  let winding = 0;
  for (let li = 0; li < shape.layers.length; li++) {
    if (li > 0) {
      if (fillHit(shape.nonZero, winding)) return true;
      winding = 0;
    }
    for (const e of shape.layers[li].edges) {
      const w = e[7];
      if (e[0] === 0) {
        if (w > 0) winding += windingLine(px, py, e[1], e[2], e[5], e[6]);
        else if (w < 0) winding += windingLine(px, py, e[5], e[6], e[1], e[2]);
        if (e[8] >= 0) {
          const sw = 0.5 * Math.max(e[8], minWidth);
          if (hitStroke(px, py, e[1], e[2], e[5], e[6], sw, sw * sw)) return true;
        }
      } else {
        if (w > 0) winding += windingCurve(px, py, e[1], e[2], e[3], e[4], e[5], e[6]);
        else if (w < 0) winding += windingCurve(px, py, e[5], e[6], e[3], e[4], e[1], e[2]);
        if (e[8] >= 0) {
          const sw = 0.5 * Math.max(e[8], minWidth);
          if (hitStrokeCurve(px, py, e[1], e[2], e[3], e[4], e[5], e[6], sw, sw * sw)) return true;
        }
      }
    }
  }
  return fillHit(shape.nonZero, winding);
}

function windingLine(px, py, bx, by, ex, ey) {
  const d0x = px - bx, d0y = py - by, d1x = ex - bx, d1y = ey - by;
  if (by <= py && py < ey && d1x * d0y >= d1y * d0x) return 1;
  if (ey <= py && py < by && d1x * d0y <= d1y * d0x) return -1;
  return 0;
}

function solveQuadratic(a, b, c) {
  if (Math.abs(a) <= COEFFICIENT_EPSILON) return b >= 0 ? [NaN, -c / b] : [-c / b, NaN];
  let disc = b * b - 4 * a * c;
  if (disc < 0) return [NaN, NaN];
  disc = Math.sqrt(disc);
  if (b >= 0) return [(-b - disc) / (2 * a), (-b + disc) / (2 * a)];
  const root0 = (-b + disc) / (2 * a), root1 = (-b - disc) / (2 * a);
  return [root1, root0];
}

function windingCurve(px, py, bx, by, kx, ky, ax, ay) {
  const x0 = bx - px, y0 = by - py, x1 = kx - px, y1 = ky - py, x2 = ax - px, y2 = ay - py;
  if ((y0 < 0 && y1 < 0 && y2 < 0) || (y0 > 0 && y1 > 0 && y2 > 0) || (x0 <= 0 && x1 <= 0 && x2 <= 0)) return 0;
  const a = y0 - 2 * y1 + y2, b = 2 * (y1 - y0), c = y0;
  const [t0, t1] = solveQuadratic(a, b, c);
  const v0 = Number.isFinite(t0), v1 = Number.isFinite(t1);
  if (!v0 && !v1) return 0;
  let winding = 0;
  const qx = x0 - 2 * x1 + x2, lx = 2 * (x1 - x0);
  const te = -0.5 * b / a;
  const monotonic = te <= 0 || te >= 1;
  if (a >= 0) {
    const yMin = monotonic ? Math.min(y0, y2) : a * te * te + b * te + c;
    if (v0 && yMin <= 0 && 0 < y0 && x0 + lx * t0 + qx * t0 * t0 > 0) winding += 1;
    if (v1 && yMin <= 0 && 0 < y2 && x0 + lx * t1 + qx * t1 * t1 > 0) winding -= 1;
  } else {
    const yMax = monotonic ? Math.max(y0, y2) : a * te * te + b * te + c;
    if (v1 && y0 <= 0 && 0 < yMax && x0 + lx * t1 + qx * t1 * t1 > 0) winding -= 1;
    if (v0 && y2 <= 0 && 0 < yMax && x0 + lx * t0 + qx * t0 * t0 > 0) winding += 1;
  }
  return winding;
}

function hitStroke(px, py, x0, y0, x1, y1, sw, sw2) {
  if (px < Math.min(x0, x1) - sw || px > Math.max(x0, x1) + sw) return false;
  if (py < Math.min(y0, y1) - sw || py > Math.max(y0, y1) + sw) return false;
  const abx = x1 - x0, aby = y1 - y0, apx = px - x0, apy = py - y0;
  const dotA = abx * apx + aby * apy;
  let dist;
  if (dotA <= 0) dist = apx * apx + apy * apy;
  else {
    const bpx = px - x1, bpy = py - y1;
    const dotB = abx * bpx + aby * bpy;
    if (dotB >= 0) dist = bpx * bpx + bpy * bpy;
    else {
      const len = abx * abx + aby * aby;
      const ex = apx - dotA * abx / len, ey = apy - dotA * aby / len;
      dist = ex * ex + ey * ey;
    }
  }
  return dist <= sw2;
}

function solveCubic(a, b, c, d) {
  if (Math.abs(a) <= COEFFICIENT_EPSILON) return solveQuadratic(b, c, d);
  const p = (b * b - 3 * a * c) / (9 * a * a);
  const q = (9 * a * b * c - 27 * a * a * d - 2 * b * b * b) / (54 * a * a * a);
  const offset = b / (3 * a);
  const disc = p * p * p - q * q;
  if (disc > 0) {
    const theta = libm.acos(q / (p * Math.sqrt(p)));
    const r = 2 * Math.sqrt(p);
    return [r * libm.cos(theta / 3) - offset,
      r * libm.cos((theta + 2 * Math.PI) / 3) - offset,
      r * libm.cos((theta + 4 * Math.PI) / 3) - offset];
  }
  const g1 = libm.cbrt(q + Math.sqrt(-disc)), g2 = libm.cbrt(q - Math.sqrt(-disc));
  const roots = [g1 + g2 - offset];
  if (disc === 0) roots.push(-0.5 * (g1 + g2) - offset);
  return roots;
}

function hitStrokeCurve(px, py, x0, y0, x1, y1, x2, y2, sw, sw2) {
  if (px < Math.min(x0, x1, x2) - sw || px > Math.max(x0, x1, x2) + sw) return false;
  if (py < Math.min(y0, y1, y2) - sw || py > Math.max(y0, y1, y2) + sw) return false;
  const ax = x1 - x0, ay = y1 - y0, bx = x2 - x1 - ax, by = y2 - y1 - ay, mx = x0 - px, my = y0 - py;
  const a = bx * bx + by * by;
  const b = 3 * (ax * bx + ay * by);
  const c = 2 * (ax * ax + ay * ay) + (mx * bx + my * by);
  const d = mx * ax + my * ay;
  const dist = t => {
    const u = 1 - t;
    const cx = u * u * x0 + 2 * u * t * x1 + t * t * x2, cy = u * u * y0 + 2 * u * t * y1 + t * t * y2;
    const dx = cx - px, dy = cy - py;
    return dx * dx + dy * dy;
  };
  let best = Math.min(dist(0), dist(1));
  for (const t of solveCubic(a, b, c, d)) if (t >= 0 && t <= 1) best = Math.min(best, dist(t));
  return best <= sw2;
}

// A font glyph (read.rs glyph shape: one byte of fill/line bits, then shape records, version 1)
// as a non-zero-winding fill, with shape_utils.rs calculate_shape_bounds (note: Ruffle passes the
// anchor as the curve start, so a curve adds its anchor and the anchor/control midpoint).
function parseGlyph(buf, pos) {
  const nb = buf[pos];
  const fillBits = nb >> 4, lineBits = nb & 15;
  const layer = { widths: [], edges: [] };
  const b = new Bits(buf, pos + 1);
  let cx = 0, cy = 0, fill0 = false, fill1 = false;
  const B = { x0: 2147483647, y0: 2147483647, x1: -2147483648, y1: -2147483648 };
  const add = (x, y) => { B.x0 = Math.min(B.x0, x); B.x1 = Math.max(B.x1, x); B.y0 = Math.min(B.y0, y); B.y1 = Math.max(B.y1, y); };
  const px = v => Math.trunc(v * 20);
  for (;;) {
    if (b.flag()) {
      const straight = b.flag();
      const n = b.ubits(4) + 2;
      const wind = fill1 ? (fill0 ? 0 : 1) : (fill0 ? -1 : 0);
      if (straight) {
        const general = b.flag();
        const vertical = !general && b.flag();
        const dx = general || !vertical ? b.sbits(n) : 0;
        const dy = general || vertical ? b.sbits(n) : 0;
        const ex = (cx + dx) | 0, ey = (cy + dy) | 0;
        layer.edges.push([0, cx, cy, 0, 0, ex, ey, wind, -1]);
        cx = ex; cy = ey; add(cx, cy);
      } else {
        const kx = (cx + b.sbits(n)) | 0, ky = (cy + b.sbits(n)) | 0;
        const ax = (kx + b.sbits(n)) | 0, ay = (ky + b.sbits(n)) | 0;
        layer.edges.push([1, cx, cy, kx, ky, ax, ay, wind, -1]);
        cx = ax; cy = ay;
        // quadratic_curve_bounds(start = anchor, 0, control, anchor) in pixels, back with from_pixels.
        const fx = ax / 20, fy = ay / 20, cxp = kx / 20, cyp = ky / 20;
        let minx = fx, maxx = fx, miny = fy, maxy = fy;
        if (cxp < minx || cxp > maxx) {
          const tx = Math.min(Math.max((fx - cxp) / (fx - cxp * 2 + fx), 0), 1), sx = 1 - tx;
          const q = sx * sx * fx + (sx * 2) * tx * cxp + tx * tx * fx;
          minx = Math.min(minx, q); maxx = Math.max(maxx, q);
        }
        if (cyp < miny || cyp > maxy) {
          const ty = Math.min(Math.max((fy - cyp) / (fy - cyp * 2 + fy), 0), 1), sy = 1 - ty;
          const q = sy * sy * fy + (sy * 2) * ty * cyp + ty * ty * fy;
          miny = Math.min(miny, q); maxy = Math.max(maxy, q);
        }
        add(px(minx), px(miny)); add(px(maxx), px(maxy));
      }
      continue;
    }
    const f = b.ubits(5);
    if (!f) break;
    if (f & 1) { const n = b.ubits(5); cx = b.sbits(n); cy = b.sbits(n); add(cx, cy); }
    if (f & 2) fill0 = b.ubits(fillBits) > 0;
    if (f & 4) fill1 = b.ubits(fillBits) > 0;
    if (f & 8) b.ubits(lineBits);
    if (f & 16) throw new Error('glyph with new styles is not ported');
  }
  const bounds = B.x1 < B.x0 || B.y1 < B.y0 ? null : { xMin: B.x0, xMax: B.x1, yMin: B.y0, yMax: B.y1 };
  return { nonZero: true, layers: [layer], calcBounds: bounds, end: b.bytePos() };
}

module.exports = { parseShape, shapeHitTest, shapeHitTestLinear, readRect, parseGlyph };
