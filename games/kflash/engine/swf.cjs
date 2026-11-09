'use strict';
// Minimal SWF reader (Dad 'n Me / Fancy Pants fork): timelines, placements, clip events,
// character bounds and raw AVM1 bytecode. Field semantics follow Ruffle's swf crate.
const zlib = require('zlib');
const shapeGeom = require('./shape.cjs');
const { decodeSwfString, setStringVersion, registerMovieData } = require('./strings.cjs');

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
    const s = decodeSwfString(this.buf, start, this.pos);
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
    records.push({ events: (events & all) >>> 0, keyCode, actions: r.bytes(length) });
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
        // read.rs read_define_text / read_text_record (static text; kept for hit tests).
        const id = t.u16();
        const bounds = t.rect(), matrix = t.matrix();
        const glyphBits = t.u8(), advanceBits = t.u8();
        const records = [];
        for (;;) {
          const flags = t.u8();
          if (!flags) break;
          const rec = { fontId: null, x: null, y: null, height: null, glyphs: [] };
          if (flags & 8) rec.fontId = t.u16();
          if (flags & 4) t.bytes(code === 11 ? 3 : 4);
          if (flags & 1) rec.x = t.i16();
          if (flags & 2) rec.y = t.i16();
          if (flags & 8) rec.height = t.u16();
          const n = t.u8();
          const b = new Bits(buf, t.pos);
          for (let i = 0; i < n; i++) rec.glyphs.push({ index: b.ubits(glyphBits), advance: b.sbits(advanceBits) });
          t.pos = b.align();
          records.push(rec);
        }
        out.characters[id] = { type: 'text', id, bounds, matrix, records, advanced: false };
        break;
      }
      case 74: { // CSMTextSettings: advanced rendering makes static text hit-test by its bounds
        const id = t.u16(), flags = t.u8();
        (out.csm ||= {})[id] = !!(flags & 0x40);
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
      case 10: { // read_define_font_1: glyph shapes follow the offset table back to back
        const id = t.u16();
        const n = Math.floor(t.u16() / 2);
        for (let i = 0; i < n - 1; i++) t.u16();
        const glyphs = [];
        for (let i = 0; i < n; i++) { const g = shapeGeom.parseGlyph(buf, t.pos); glyphs.push({ pos: t.pos, bounds: null, geometry: g }); t.pos = g.end; }
        out.characters[id] = { type: 'font', id, version: 1, scale: 1024, glyphs, body: buf };
        break;
      }
      case 48: case 75: { // read_define_font_2 (DefineFont3 stores 20x the coordinates)
        const id = t.u16();
        const flags = t.u8();
        t.u8(); t.bytes(t.u8());
        const n = t.u16();
        const wide = !!(flags & 0x08), wideCodes = !!(flags & 0x04);
        const glyphs = [];
        if (n === 0) { /* the code table offset may or may not be present */ }
        else {
          const ref = t.pos;
          const offsets = [];
          for (let i = 0; i < n; i++) offsets.push(wide ? t.u32() : t.u16());
          const codeOffset = wide ? t.u32() : t.u16();
          for (let i = 0; i < n; i++) glyphs.push({ pos: ref + offsets[i], bounds: null, geometry: null });
          t.pos = ref + codeOffset;
          for (let i = 0; i < n; i++) { if (wideCodes) t.u16(); else t.u8(); }
          if (flags & 0x80) {
            t.u16(); t.u16(); t.i16();
            for (let i = 0; i < n; i++) t.u16();
            if (t.pos < next) for (let i = 0; i < n; i++) glyphs[i].bounds = t.rect();
          }
        }
        out.characters[id] = { type: 'font', id, version: code === 75 ? 3 : 2, scale: code === 75 ? 20480 : 1024, glyphs, body: buf };
        break;
      }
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
            conds.push({ cond, actions: buf.subarray(t.pos, actEnd) });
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
      case 12: frame.tags.push({ tag: 'action', actions: buf.subarray(body, next) }); break;
      case 59: { const id = t.u16(); frame.tags.push({ tag: 'initaction', id, actions: buf.subarray(t.pos, next) }); break; }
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
      case 57: case 71: {   // ImportAssets / ImportAssets2 (read.rs read_import_assets[_2])
        const url = t.str();
        if (code === 71) { t.u8(); t.u8(); }
        const n = t.u16();
        const assets = [];
        for (let i = 0; i < n; i++) { const id = t.u16(); assets.push({ id, name: t.str() }); }
        (out.imports || (out.imports = [])).push({ url, assets });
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

// _droptarget can only be read by name or as GetProperty index 14 (push 14; GetProperty). The drop
// target pick that update_drag runs has no other observable effect, so the player skips it when the
// movie contains neither.
function usesDropTarget(body) {
  if (/_droptarget/i.test(body.toString('latin1'))) return true;
  const pats = [[7, 14, 0, 0, 0, 0x22], [1, 0, 0, 0x60, 0x41, 0x22], [6, 0, 0, 0x2c, 0x40, 0, 0, 0, 0, 0x22]].map(a => Buffer.from(a));
  return pats.some(p => body.indexOf(p) >= 0);
}

function parseSwf(data) {
  const sig = data.toString('latin1', 0, 3);
  const version = data[3];
  setStringVersion(version);
  let body;
  if (sig === 'CWS') body = Buffer.concat([data.subarray(0, 8), zlib.inflateSync(data.subarray(8))]);
  else if (sig === 'FWS') body = data;
  else throw new Error('Unsupported SWF signature ' + sig);
  // Action blocks stay views into the movie data: Ruffle's action reader runs from a block's start to
  // the end of the movie and jumps are relative to the whole movie data (avm.cjs program()).
  registerMovieData(body.subarray(8));
  const r = new Reader(body, 8);
  const stage = r.rect();
  const frameRate = r.u16() / 256;
  const frameCount = r.u16();
  const out = { version, stage, frameRate, frameCount, characters: {}, exports: {}, background: 0xffffff,
    usesDropTarget: usesDropTarget(body) };
  const root = { type: 'sprite', id: 0, frameCount, frames: null, labels: {} };
  root.frames = readTags(body, r.pos, body.length, version, out, root);
  for (const [id, advanced] of Object.entries(out.csm || {})) if (out.characters[id] && out.characters[id].type === 'text') out.characters[id].advanced = advanced;
  out.root = root;
  // Each character remembers the movie (library) it was defined in: an imported character's
  // children and fonts are looked up in its own movie (library.rs: one library per movie).
  root.lib = out;
  for (const c of Object.values(out.characters)) if (c) Object.defineProperty(c, 'lib', { value: out, writable: true, enumerable: false });
  // movie_clip.rs register_export: a sprite's exported_name (the last export naming it) is what
  // Object.registerClass binds to.
  for (const [name, id] of Object.entries(out.exports)) { const c = out.characters[id]; if (c && c.type === 'sprite') c.exportedName = name; }
  return out;
}

module.exports = { parseSwf };
