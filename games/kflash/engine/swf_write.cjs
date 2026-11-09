'use strict';
// SWF tag tree rewriting for the Ruffle reference harness: AVM1 bytecode surgery
// (with branch and function-size fixups), tag re-serialization and a tiny assembler.
const zlib = require('zlib');

// ------------------------------------------------------------------ raw tags
function readTagList(buf, start, end) {
  const tags = [];
  let pos = start;
  while (pos < end) {
    const head = buf.readUInt16LE(pos); pos += 2;
    const code = head >> 6;
    let len = head & 63;
    if (len === 63) { len = buf.readUInt32LE(pos); pos += 4; }
    const body = buf.subarray(pos, pos + len);
    pos += len;
    const tag = { code, body };
    if (code === 39) { tag.spriteId = body.readUInt16LE(0); tag.frameCount = body.readUInt16LE(2); tag.children = readTagList(body, 4, body.length); }
    tags.push(tag);
    if (code === 0) break;
  }
  return tags;
}
function tagBytes(code, body) {
  const long = body.length >= 63 || [6, 21, 35, 20, 36, 26].includes(code) && body.length >= 63;
  const head = Buffer.alloc(long ? 6 : 2);
  head.writeUInt16LE((code << 6) | (long ? 63 : body.length), 0);
  if (long) head.writeUInt32LE(body.length, 2);
  return Buffer.concat([head, body]);
}
function writeTagList(tags) {
  return Buffer.concat(tags.map(t => {
    if (t.code === 39) {
      const head = Buffer.alloc(4);
      head.writeUInt16LE(t.spriteId, 0); head.writeUInt16LE(t.frameCount, 2);
      return tagBytes(39, Buffer.concat([head, writeTagList(t.children)]));
    }
    return tagBytes(t.code, t.body);
  }));
}
function readSwf(data) {
  const sig = data.toString('latin1', 0, 3);
  const body = sig === 'CWS' ? Buffer.concat([data.subarray(0, 8), zlib.inflateSync(data.subarray(8))]) : data;
  // header: RECT + frame rate + frame count
  const nbits = body[8] >> 3;
  const rectBytes = Math.ceil((5 + 4 * nbits) / 8);
  const headerEnd = 8 + rectBytes + 4;
  return { version: data[3], header: body.subarray(8, headerEnd), tags: readTagList(body, headerEnd, body.length) };
}
function writeSwf(swf, compress = false) {
  const rest = Buffer.concat([swf.header, writeTagList(swf.tags)]);
  const head = Buffer.alloc(8);
  head.write(compress ? 'CWS' : 'FWS', 0, 'latin1');
  head[3] = swf.version;
  head.writeUInt32LE(8 + rest.length, 4);
  return Buffer.concat([head, compress ? zlib.deflateSync(rest) : rest]);
}

// ------------------------------------------------------------------ bytecode rewriting
// `rewrite(op, data)` returns null (keep) or an array of raw action Buffers that replace it.
function rewriteActions(buf, rewrite) {
  const items = [];
  let pos = 0;
  while (pos < buf.length) {
    const start = pos;
    const op = buf[pos++];
    let len = 0;
    if (op >= 0x80) { len = buf.readUInt16LE(pos); pos += 2; }
    let data = buf.subarray(pos, pos + len);
    pos += len;
    const item = { start, op, data, end: pos };
    if (op === 0x9b || op === 0x8e) {
      const size = data.readUInt16LE(data.length - 2);
      item.bodyLength = size;
      item.bodySrc = buf.subarray(pos, pos + size);
      item.body = rewriteActions(item.bodySrc, rewrite);
      pos += size;
      item.end = pos;
    }
    items.push(item);
    if (op === 0) break;
  }
  let changed = false;
  const pieces = items.map(it => {
    if (it.op === 0x9b || it.op === 0x8e) {
      if (it.body !== it.bodySrc) changed = true;
      const d = Buffer.from(it.data);
      d.writeUInt16LE(it.body.length, d.length - 2);
      return [encode(it.op, d), it.body];
    }
    const r = rewrite(it.op, it.data);
    if (r) { changed = true; return r; }
    return [buf.subarray(it.start, it.end)];
  });
  // Untouched blocks keep their exact bytes (obfuscated code is not always re-encodable).
  if (!changed) return buf;
  // Obfuscated code branches into the middle of instructions, so map every old byte offset:
  // an offset inside an unchanged instruction keeps its distance from that instruction's start.
  const newStart = [];
  let cur = 0;
  for (const p of pieces) { newStart.push(cur); cur += p.reduce((s, b) => s + b.length, 0); }
  const total = cur;
  const mapOffset = old => {
    if (old >= buf.length) return total + (old - buf.length);
    let lo = 0, hi = items.length - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (items[mid].start <= old) lo = mid; else hi = mid - 1; }
    const it = items[lo];
    if (it.op === 0x9b || it.op === 0x8e) {
      const head = it.end - it.start - it.bodyLength;
      if (old - it.start >= head) throw new Error('branch into a function body at ' + old);
    } else if (pieces[lo].length !== 1 || pieces[lo][0].length !== it.end - it.start) {
      if (old !== it.start) throw new Error('branch into a rewritten action at ' + old);
    }
    return newStart[lo] + (old - it.start);
  };
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    if (it.op !== 0x99 && it.op !== 0x9d) continue;
    const t = mapOffset(it.end + it.data.readInt16LE(0));
    const newEnd = newStart[i] + 5;
    const d = Buffer.alloc(2);
    d.writeInt16LE(t - newEnd, 0);
    pieces[i] = [encode(it.op, d)];
  }
  return Buffer.concat(pieces.flat());
}
function encode(op, data) {
  if (op < 0x80) return Buffer.from([op]);
  const h = Buffer.alloc(3);
  h[0] = op; h.writeUInt16LE(data.length, 1);
  return Buffer.concat([h, data]);
}

// PlaceObject2/3 with clip actions: rebuild the action records.
function rewritePlaceObject2(body, version, fn, po3 = false) {
  const flags = po3 ? body.readUInt16LE(0) : body[0];
  if (!(flags & 0x80)) return body;
  // Walk the fixed fields to find where CLIPACTIONS begins.
  let pos = po3 ? 4 : 3;
  const str = () => { while (body[pos] !== 0) pos++; pos++; };
  if (po3 && ((flags & 0x800) || ((flags & 0x1000) && !(flags & 2)))) str();
  if (flags & 2) pos += 2;
  if (flags & 4) pos = skipMatrix(body, pos);
  if (flags & 8) pos = skipCxform(body, pos, true);
  if (flags & 16) pos += 2;
  if (flags & 32) { while (body[pos] !== 0) pos++; pos++; }
  if (flags & 64) pos += 2;
  if (po3) {
    if (flags & 0x100) {
      const n = body[pos++];
      for (let i = 0; i < n; i++) {
        const type = body[pos++];
        const size = [23, 9, 15, 27, -1, -1, 80, -1][type];
        if (size >= 0) pos += size;
        else if (type === 5) pos += 2 + 8 + 4 * body[pos] * body[pos + 1] + 5;
        else pos += 1 + 5 * body[pos] + 19;
      }
    }
    if (flags & 0x200) pos += 1;
    if (flags & 0x400) pos += 1;
    if (flags & 0x2000) pos += 1;
    if (flags & 0x4000) pos += 4;
  }
  const head = body.subarray(0, pos);
  const out = [head, body.subarray(pos, pos + 2)];
  pos += 2;
  const fw = version >= 6 ? 4 : 2;
  out.push(body.subarray(pos, pos + fw)); pos += fw;
  for (;;) {
    const events = fw === 4 ? body.readUInt32LE(pos) : body.readUInt16LE(pos);
    if (!events) { out.push(body.subarray(pos, pos + fw)); break; }
    out.push(body.subarray(pos, pos + fw)); pos += fw;
    let len = body.readUInt32LE(pos); pos += 4;
    let key = null;
    if (events & (1 << 17)) { key = body.subarray(pos, pos + 1); pos += 1; len -= 1; }
    const actions = fn(body.subarray(pos, pos + len));
    pos += len;
    const sz = Buffer.alloc(4); sz.writeUInt32LE(actions.length + (key ? 1 : 0), 0);
    out.push(sz); if (key) out.push(key); out.push(actions);
  }
  return Buffer.concat(out);
}
function bitsHelper() { return {}; }
function skipMatrix(buf, pos) {
  let bit = pos * 8;
  const ub = n => { let v = 0; for (let i = 0; i < n; i++, bit++) v = v * 2 + ((buf[bit >> 3] >> (7 - (bit & 7))) & 1); return v; };
  if (ub(1)) { const n = ub(5); bit += 2 * n; }
  if (ub(1)) { const n = ub(5); bit += 2 * n; }
  const n = ub(5); bit += 2 * n;
  return Math.ceil(bit / 8);
}
function skipCxform(buf, pos, alpha) {
  let bit = pos * 8;
  const ub = n => { let v = 0; for (let i = 0; i < n; i++, bit++) v = v * 2 + ((buf[bit >> 3] >> (7 - (bit & 7))) & 1); return v; };
  const add = ub(1), mult = ub(1), n = ub(4);
  const k = alpha ? 4 : 3;
  bit += (add ? k * n : 0) + (mult ? k * n : 0);
  return Math.ceil(bit / 8);
}

// Apply `fn(actions) -> actions` to every action block in the tag tree.
function mapActionBlocks(tags, version, fn) {
  for (const t of tags) {
    if (t.code === 12) t.body = fn(t.body);
    else if (t.code === 59) t.body = Buffer.concat([t.body.subarray(0, 2), fn(t.body.subarray(2))]);
    else if (t.code === 26) t.body = rewritePlaceObject2(t.body, version, fn);
    else if (t.code === 70) t.body = rewritePlaceObject2(t.body, version, fn, true);
    else if (t.code === 39) mapActionBlocks(t.children, version, fn);
  }
}

// ------------------------------------------------------------------ assembler
class Asm {
  constructor() { this.parts = []; this.labels = new Map(); this.fixups = []; this.size = 0; }
  raw(b) { this.parts.push(b); this.size += b.length; return this; }
  op(code, data) { return this.raw(encode(code, data || Buffer.alloc(0))); }
  push(...values) {
    const chunks = values.map(v => {
      if (v && typeof v === 'object' && 'r' in v) return Buffer.from([4, v.r]);
      // UTF-8 as read for SWF6+ (identical to the SWF4/5 encoding for the ASCII strings the harness uses).
      if (typeof v === 'string') return Buffer.concat([Buffer.from([0]), Buffer.from(v, 'utf8'), Buffer.from([0])]);
      if (typeof v === 'boolean') return Buffer.from([5, v ? 1 : 0]);
      if (v === null) return Buffer.from([2]);
      if (v === undefined) return Buffer.from([3]);
      if (Number.isInteger(v) && v >= -2147483648 && v <= 2147483647) { const b = Buffer.alloc(5); b[0] = 7; b.writeInt32LE(v, 1); return b; }
      const b = Buffer.alloc(9); b[0] = 6; const t = Buffer.alloc(8); t.writeDoubleLE(v, 0); t.copy(b, 1, 4, 8); t.copy(b, 5, 0, 4); return b;
    });
    return this.op(0x96, Buffer.concat(chunks));
  }
  label(name) { this.labels.set(name, this.size); return this; }
  branch(code, name) { this.fixups.push({ at: this.size, name }); return this.op(code, Buffer.alloc(2)); }
  jump(name) { return this.branch(0x99, name); }
  if(name) { return this.branch(0x9d, name); }
  storeReg(r) { return this.op(0x87, Buffer.from([r])); }
  fn2(params, registerCount, flags, body) {
    const parts = [Buffer.from([0])];
    const n = Buffer.alloc(2); n.writeUInt16LE(params.length, 0); parts.push(n);
    parts.push(Buffer.from([registerCount]));
    const f = Buffer.alloc(2); f.writeUInt16LE(flags, 0); parts.push(f);
    for (const [reg, name] of params) parts.push(Buffer.from([reg]), Buffer.from(name + '\0', 'latin1'));
    const code = body.build();
    const s = Buffer.alloc(2); s.writeUInt16LE(code.length, 0); parts.push(s);
    this.op(0x8e, Buffer.concat(parts));
    return this.raw(code);
  }
  build() {
    const buf = Buffer.concat(this.parts);
    for (const { at, name } of this.fixups) {
      const target = this.labels.get(name);
      if (target === undefined) throw new Error('missing label ' + name);
      buf.writeInt16LE(target - (at + 5), at + 3);
    }
    return buf;
  }
}
const OPS = { pop: 0x17, getVar: 0x1c, setVar: 0x1d, getMember: 0x4e, setMember: 0x4f, callFunction: 0x3d,
  callMethod: 0x52, add2: 0x47, sub: 0x0b, mul: 0x0c, div: 0x0d, mod: 0x3f, bitAnd: 0x60, bitOr: 0x61, bitXor: 0x62,
  shl: 0x63, shr: 0x64, ushr: 0x65, less2: 0x48, greater: 0x67, equals2: 0x49, not: 0x12, increment: 0x50,
  ret: 0x3e, trace: 0x26, toInteger: 0x18, dup: 0x4c, end: 0x00, stop: 0x07 };
for (const [name, code] of Object.entries(OPS)) Asm.prototype[name] = function () { return this.op(code); };

module.exports = { readSwf, writeSwf, rewriteActions, mapActionBlocks, Asm, encode };
