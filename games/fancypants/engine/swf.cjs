'use strict';
// Minimal SWF reader (forked from Dad 'n Me for SWF8 Fancy Pants): timelines, placements, clip events,
// character bounds and raw AVM1 bytecode. Field semantics follow Ruffle's swf crate.
const zlib = require('zlib');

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
  bitFlag() { return this.ubits(1) === 1; }
  align() { if (this.bit) { this.bit = 0; this.pos++; } return this.pos; }
}

class Reader {
  constructor(buf, pos = 0, end = buf.length) { this.buf = buf; this.pos = pos; this.end = end; }
  u8() { return this.buf[this.pos++]; }
  u16() { const v = this.buf.readUInt16LE(this.pos); this.pos += 2; return v; }
  i16() { const v = this.buf.readInt16LE(this.pos); this.pos += 2; return v; }
  u32() { const v = this.buf.readUInt32LE(this.pos); this.pos += 4; return v; }
  str() {
    const start = this.pos;
    while (this.buf[this.pos] !== 0) this.pos++;
    const s = this.buf.toString('latin1', start, this.pos);
    this.pos++;
    return s;
  }
  bytes(n) { const b = this.buf.subarray(this.pos, this.pos + n); this.pos += n; return b; }
  rect() {
    const b = new Bits(this.buf, this.pos);
    const n = b.ubits(5);
    const r = { xMin: b.sbits(n), xMax: b.sbits(n), yMin: b.sbits(n), yMax: b.sbits(n) };
    this.pos = b.align();
    return r;
  }
  matrix() {
    const b = new Bits(this.buf, this.pos);
    // Fixed16 values; Ruffle's render matrix stores them as f32.
    const m = { a: 1, b: 0, c: 0, d: 1, tx: 0, ty: 0 };
    if (b.bitFlag()) { const n = b.ubits(5); m.a = b.sbits(n) / 65536; m.d = b.sbits(n) / 65536; }
    if (b.bitFlag()) { const n = b.ubits(5); m.b = b.sbits(n) / 65536; m.c = b.sbits(n) / 65536; }
    const n = b.ubits(5);
    m.tx = b.sbits(n); m.ty = b.sbits(n);
    this.pos = b.align();
    for (const k of ['a', 'b', 'c', 'd']) m[k] = Math.fround(m[k]);
    return m;
  }
  cxform(alpha) {
    const b = new Bits(this.buf, this.pos);
    const hasAdd = b.bitFlag(), hasMult = b.bitFlag(), n = b.ubits(4);
    const c = { rm: 256, gm: 256, bm: 256, am: 256, ra: 0, ga: 0, ba: 0, aa: 0 };
    if (hasMult) { c.rm = b.sbits(n); c.gm = b.sbits(n); c.bm = b.sbits(n); if (alpha) c.am = b.sbits(n); }
    if (hasAdd) { c.ra = b.sbits(n); c.ga = b.sbits(n); c.ba = b.sbits(n); if (alpha) c.aa = b.sbits(n); }
    this.pos = b.align();
    return c;
  }
}

function clipActions(r, version) {
  r.u16();
  const flags = () => (version >= 6 ? r.u32() : r.u16());
  const all = flags();
  const records = [];
  for (;;) {
    const events = flags();
    if (!events) break;
    let length = r.u32();
    let keyCode = null;
    if (events & (1 << 17)) { keyCode = r.u8(); length -= 1; }
    records.push({ events: (events & all) >>> 0, keyCode, actions: Buffer.from(r.bytes(length)) });
  }
  return records;
}

// Filter records only need skipping (Ruffle read_filter field sizes).
function skipFilter(t) {
  const type = t.u8();
  const size = [23, 9, 15, 27, -1, -1, 80, -1][type];
  if (size === undefined) throw new Error('Invalid filter type ' + type);
  if (size >= 0) { t.bytes(size); return; }
  if (type === 5) { const cols = t.u8(), rows = t.u8(); t.bytes(8 + 4 * cols * rows + 5); return; }
  const n = t.u8();
  t.bytes(5 * n + 19);
}

function readTags(buf, start, end, version, out, sprite) {
  const r = new Reader(buf, start, end);
  const frames = [];
  let frame = { tags: [], label: null };
  while (r.pos < end) {
    const head = r.u16();
    const code = head >> 6;
    let len = head & 63;
    if (len === 63) len = r.u32();
    const body = r.pos, next = body + len;
    const t = new Reader(buf, body, next);
    switch (code) {
      case 0: r.pos = end; break;
      case 1: frames.push(frame); frame = { tags: [], label: null }; break;
      case 2: case 22: case 32: case 83: {
        const id = t.u16();
        const version = code === 2 ? 1 : code === 22 ? 2 : code === 32 ? 3 : 4;
        // Geometry is parsed on first hit test (shape.cjs).
        out.characters[id] = { type: 'shape', id, bounds: t.rect(), version, body: buf.subarray(body, next), geometry: null };
        break;
      }
      case 46: case 84: {
        const id = t.u16();
        out.characters[id] = { type: 'morph', id, start: t.rect(), end: t.rect() };
        break;
      }
      case 11: case 33: {
        const id = t.u16();
        out.characters[id] = { type: 'text', id, bounds: t.rect() };
        break;
      }
      case 37: {
        const id = t.u16();
        const bounds = t.rect();
        const flags = t.u16();
        const c = { type: 'edittext', id, bounds, flags };
        if (flags & 0x0001) { t.u16(); t.u16(); }
        if (flags & 0x8000) t.str();
        if (flags & 0x0004) t.bytes(4);
        if (flags & 0x0002) t.u16();
        if (flags & 0x2000) { t.bytes(9); }
        c.variable = t.str();
        if (flags & 0x0080) c.initialText = t.str();
        out.characters[id] = c;
        break;
      }
      case 6: case 20: case 21: case 35: case 36: {
        const id = t.u16();
        out.characters[id] = { type: 'bitmap', id };
        break;
      }
      case 10: case 48: case 75: { const id = t.u16(); out.characters[id] = { type: 'font', id }; break; }
      case 14: { const id = t.u16(); out.characters[id] = { type: 'sound', id }; break; }
      case 34: {
        const id = t.u16();
        const flags = t.u8();
        let actionOffset = t.u16();
        const records = [];
        const recStart = t.pos;
        for (;;) {
          const f = t.u8();
          if (f === 0) break;
          const rec = { states: f & 15, id: t.u16(), depth: t.u16(), matrix: t.matrix() };
          rec.cxform = t.cxform(true);
          records.push(rec);
        }
        const conds = [];
        if (actionOffset) {
          t.pos = recStart - 2 + actionOffset;
          for (;;) {
            const size = t.u16();
            const cond = t.u16();
            const actEnd = size ? t.pos - 4 + size : next;
            conds.push({ cond, actions: Buffer.from(buf.subarray(t.pos, actEnd)) });
            t.pos = actEnd;
            if (!size) break;
          }
        }
        out.characters[id] = { type: 'button', id, trackAsMenu: !!(flags & 1), records, conds };
        break;
      }
      case 39: {
        const id = t.u16();
        const frameCount = t.u16();
        const s = { type: 'sprite', id, frameCount, frames: null, labels: {} };
        out.characters[id] = s;
        s.frames = readTags(buf, t.pos, next, version, out, s);
        break;
      }
      case 26: {
        const flags = t.u8();
        const p = { tag: 'place', depth: t.u16(), move: !!(flags & 1) };
        if (flags & 2) p.id = t.u16();
        if (flags & 4) p.matrix = t.matrix();
        if (flags & 8) p.cxform = t.cxform(true);
        if (flags & 16) p.ratio = t.u16();
        if (flags & 32) p.name = t.str();
        if (flags & 64) p.clipDepth = t.u16();
        if (flags & 128) p.clipActions = clipActions(t, version);
        frame.tags.push(p);
        break;
      }
      case 70: {
        // PlaceObject3 (Ruffle read_place_object_2_or_3): u16 flags, filters/blend/cache/visible before clip actions.
        const flags = t.u16();
        const p = { tag: 'place', depth: t.u16(), move: !!(flags & 1) };
        const hasImage = !!(flags & 0x1000), hasChar = !!(flags & 2);
        if ((flags & 0x800) || (hasImage && !hasChar)) p.className = t.str();
        if (hasChar) p.id = t.u16();
        if (flags & 4) p.matrix = t.matrix();
        if (flags & 8) p.cxform = t.cxform(true);
        if (flags & 16) p.ratio = t.u16();
        if (flags & 32) p.name = t.str();
        if (flags & 64) p.clipDepth = t.u16();
        if (flags & 0x100) { const n = t.u8(); for (let i = 0; i < n; i++) skipFilter(t); }
        if (flags & 0x200) p.blendMode = t.u8();
        if (flags & 0x400) p.cacheAsBitmap = t.pos < next ? t.u8() !== 0 : true;
        if (flags & 0x2000) p.visible = t.u8() !== 0;
        if (flags & 0x4000) t.bytes(4);
        if (flags & 128) p.clipActions = clipActions(t, version);
        frame.tags.push(p);
        break;
      }
      case 4: {
        const p = { tag: 'place', depth: 0, move: false };
        p.id = t.u16(); p.depth = t.u16(); p.matrix = t.matrix();
        if (t.pos < next) p.cxform = t.cxform(false);
        frame.tags.push(p);
        break;
      }
      case 28: frame.tags.push({ tag: 'remove', depth: t.u16() }); break;
      case 5: t.u16(); frame.tags.push({ tag: 'remove', depth: t.u16() }); break;
      case 12: frame.tags.push({ tag: 'action', actions: Buffer.from(buf.subarray(body, next)) }); break;
      case 59: { const id = t.u16(); frame.tags.push({ tag: 'initaction', id, actions: Buffer.from(buf.subarray(t.pos, next)) }); break; }
      case 43: {
        const name = t.str();
        frame.label = name;
        frame.tags.push({ tag: 'label', name });
        break;
      }
      case 56: {
        const n = t.u16();
        for (let i = 0; i < n; i++) { const id = t.u16(); out.exports[t.str()] = id; }
        break;
      }
      case 15: { const id = t.u16(); frame.tags.push({ tag: 'sound', id, info: Buffer.from(buf.subarray(t.pos, next)) }); break; }
      case 9: out.background = buf.readUIntBE(body, 3); break;
      default: break;
    }
    r.pos = next;
  }
  if (sprite) {
    frames.forEach((f, i) => { if (f.label !== null) sprite.labels[f.label.toLowerCase()] ??= i + 1; });
  }
  return frames;
}

function parseSwf(data) {
  const sig = data.toString('latin1', 0, 3);
  const version = data[3];
  let body;
  if (sig === 'CWS') body = Buffer.concat([data.subarray(0, 8), zlib.inflateSync(data.subarray(8))]);
  else if (sig === 'FWS') body = data;
  else throw new Error('Unsupported SWF signature ' + sig);
  const r = new Reader(body, 8);
  const stage = r.rect();
  const frameRate = r.u16() / 256;
  const frameCount = r.u16();
  const out = { version, stage, frameRate, frameCount, characters: {}, exports: {}, background: 0xffffff };
  const root = { type: 'sprite', id: 0, frameCount, frames: null, labels: {} };
  root.frames = readTags(body, r.pos, body.length, version, out, root);
  out.root = root;
  return out;
}

module.exports = { parseSwf };
