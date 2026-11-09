'use strict';
// Flattens the instrumented SWF (timelines, characters, decoded AVM1 bytecode, strings) into one
// int32 image shared by the C++ host engine and the CUDA kernel. Layout: see SECTIONS / engine.h.
const fs = require('fs');
const path = require('path');
const { parseSwf } = require('../swf.cjs');
const { decode } = require('../avm.cjs');
const { build } = require('../harness.cjs');
const { NAMES } = require('./names.cjs');

const SECTIONS = ['strOffsets', 'strBytes', 'strLower', 'strHash', 'chars', 'sprites', 'labelFrames', 'frames', 'tags',
  'clipActions', 'blocks', 'ins', 'pushVals', 'doubles', 'pools', 'poolStrs', 'funcs', 'params', 'exports',
  'buttonRecords', 'labels', 'labelClass', 'meta'];
const CHAR = { none: 0, shape: 1, morph: 2, text: 3, bitmap: 4, edittext: 5, button: 6, sprite: 7, sound: 8, font: 9 };
const TAG = { place: 1, remove: 2, action: 3 };
const TAG_STRIDE = 24, CHAR_STRIDE = 8, INS_STRIDE = 4;

function fnv(bytes) {
  let h = 0x811c9dc5;
  for (const b of bytes) { h ^= b; h = Math.imul(h, 0x01000193) >>> 0; }
  return h >>> 0;
}

function buildProgram(swfBytes) {
  const swf = parseSwf(swfBytes);
  const strings = [], strIndex = new Map();
  const str = s => {
    if (s === undefined || s === null) return -1;
    let id = strIndex.get(s);
    if (id === undefined) { id = strings.length; strings.push(s); strIndex.set(s, id); }
    return id;
  };
  for (const n of NAMES) str(n);
  const f32 = new Float32Array(1), i32 = new Int32Array(f32.buffer);
  const fbits = v => { f32[0] = v; return i32[0]; };
  const out = Object.fromEntries(SECTIONS.map(s => [s, []]));
  const doubles = out.doubles;
  const dbl = v => { doubles.push(v); return doubles.length - 1; };

  const mentions = (buf, name) => decode(buf).some(i => (i.values && i.values.some(v => v[0] === 0 && v[1].toLowerCase() === name))
    || (i.strings && i.strings.some(x => x.toLowerCase() === name)) || (i.fn && mentions(i.fn.body, name)));
  // ---- code blocks (functions are separate blocks)
  const blockOf = new Map();
  const funcs = out.funcs, params = out.params;
  function block(buf) {
    if (blockOf.has(buf)) return blockOf.get(buf);
    const id = out.blocks.length / 2;
    blockOf.set(buf, id);
    out.blocks.push(0, 0);
    const list = decode(buf);
    const encoded = [];
    for (const ins of list) {
      let a = 0, b = 0, c = 0;
      switch (ins.op) {
        case 0x96:
          a = out.pushVals.length / 2; b = ins.values.length;
          for (const [t, v] of ins.values) {
            switch (t) {
              case 0: out.pushVals.push(0, str(v)); break;
              case 1: case 6: out.pushVals.push(1, dbl(v)); break;
              case 2: out.pushVals.push(2, 0); break;
              case 3: out.pushVals.push(3, 0); break;
              case 4: out.pushVals.push(4, v); break;
              case 5: out.pushVals.push(5, v ? 1 : 0); break;
              case 7: out.pushVals.push(1, dbl(v)); break;
              case 8: out.pushVals.push(8, v); break;
              default: throw new Error('push type ' + t);
            }
          }
          break;
        case 0x88: a = out.pools.length / 2; out.pools.push(out.poolStrs.length, ins.strings.length); for (const s of ins.strings) out.poolStrs.push(str(s)); break;
        case 0x99: case 0x9d: a = ins.target; break;
        case 0x87: a = ins.reg; break;
        case 0x81: a = ins.frame; break;
        case 0x8c: case 0x8b: a = str(ins.str); break;
        case 0x9f: a = ins.play ? 1 : 0; b = ins.sceneBias; break;
        case 0x9b: case 0x8e: {
          const f = ins.fn;
          a = funcs.length / 8;
          funcs.push(str(f.name || ''), f.params.length, params.length / 2, f.registerCount, f.flags, -1, f.v2 ? 1 : 0, 0);
          for (const p of f.params) params.push(p.register, str(p.name));
          c = a;
          encoded.push([ins.op, a, b, c, f]);
          continue;
        }
        default: break;
      }
      encoded.push([ins.op, a, b, c]);
    }
    // function bodies after this block's instructions are fixed (recursion appends new blocks)
    for (const e of encoded) if (e[4]) {
      funcs[e[1] * 8 + 5] = block(e[4].body);
      // needsArguments: the body (or a nested body) names 'arguments'; otherwise the object is unobservable.
      funcs[e[1] * 8 + 7] = mentions(e[4].body, 'arguments') ? 1 : 0;
    }
    out.blocks[id * 2] = out.ins.length / INS_STRIDE;
    out.blocks[id * 2 + 1] = encoded.length;
    for (const e of encoded) out.ins.push(e[0], e[1], e[2], e[3]);
    return id;
  }

  // ---- characters and timelines
  let maxId = 0;
  for (const k of Object.keys(swf.characters)) maxId = Math.max(maxId, +k);
  const chars = out.chars;
  for (let i = 0; i <= maxId; i++) chars.push(...new Array(CHAR_STRIDE).fill(0));
  const spriteIndex = new Map();
  const sprites = [swf.root, ...Object.values(swf.characters).filter(c => c.type === 'sprite')];
  sprites.forEach((s, i) => spriteIndex.set(s, i));
  const rect = r => [r.xMin, r.xMax, r.yMin, r.yMax];
  for (const c of Object.values(swf.characters)) {
    const base = c.id * CHAR_STRIDE;
    chars[base] = CHAR[c.type] || 0;
    if (c.type === 'shape' || c.type === 'text' || c.type === 'edittext') chars.splice(base + 1, 4, ...rect(c.bounds));
    else if (c.type === 'morph') chars.splice(base + 1, 4, ...rect(c.start));
    else if (c.type === 'sprite') chars[base + 1] = spriteIndex.get(c);
    else if (c.type === 'button') {
      chars[base + 1] = out.buttonRecords.length / 8;
      const recs = c.records.filter(r => r.states & 1);
      chars[base + 2] = recs.length;
      for (const r of recs) out.buttonRecords.push(r.id, r.depth, fbits(r.matrix.a), fbits(r.matrix.b), fbits(r.matrix.c), fbits(r.matrix.d), r.matrix.tx, r.matrix.ty);
    }
  }
  for (const s of sprites) {
    // sprite: frameCount, firstFrame, nFrames, firstLabelFrame (per frame label strId, start)
    const labels = Object.entries(s.labels);
    out.sprites.push(s.frameCount, out.frames.length / 2, s.frames.length, out.labelFrames.length / 2, out.labels.length / 2, labels.length);
    for (const [name, frame] of labels) out.labels.push(str(name), frame);
    // Label of each frame as env_core.cjs labelTable(): the last label (stable frame order) starting at or before it.
    const starts = labels.slice().sort((a, b) => a[1] - b[1]);
    for (let f = 0; f <= s.frames.length + 1; f++) {
      let best = -1, start = 0;
      for (const [name, frame] of starts) if (frame <= f) { best = str(name); start = frame; }
      out.labelFrames.push(best, start);
    }
    for (const fr of s.frames) {
      out.frames.push(out.tags.length / TAG_STRIDE, fr.tags.length);
      for (const t of fr.tags) {
        const row = new Array(TAG_STRIDE).fill(0);
        if (t.tag === 'place') {
          row[0] = TAG.place; row[1] = t.depth;
          let flags = t.move ? 1 : 0;
          if (t.id !== undefined) { flags |= 2; row[3] = t.id; }
          if (t.matrix) { flags |= 4; row[4] = fbits(t.matrix.a); row[5] = fbits(t.matrix.b); row[6] = fbits(t.matrix.c); row[7] = fbits(t.matrix.d); row[8] = t.matrix.tx; row[9] = t.matrix.ty; }
          if (t.cxform) { flags |= 8; const x = t.cxform; row.splice(10, 8, x.rm, x.gm, x.bm, x.am, x.ra, x.ga, x.ba, x.aa); }
          if (t.ratio !== undefined) { flags |= 16; row[18] = t.ratio; }
          if (t.name !== undefined) { flags |= 32; row[19] = str(t.name); }
          if (t.clipDepth !== undefined) { flags |= 64; row[20] = t.clipDepth; }
          if (t.clipActions) {
            flags |= 128; row[21] = out.clipActions.length / 3; row[22] = t.clipActions.length;
            for (const r of t.clipActions) out.clipActions.push(r.events, r.keyCode || 0, block(r.actions));
          }
          row[2] = flags;
        } else if (t.tag === 'remove') { row[0] = TAG.remove; row[1] = t.depth; }
        else if (t.tag === 'action') { row[0] = TAG.action; row[1] = t.actions.length ? block(t.actions) : -1; }
        else continue;
        out.tags.push(...row);
      }
      // tag count excludes skipped labels/sounds
      out.frames[out.frames.length - 1] = out.tags.length / TAG_STRIDE - out.frames[out.frames.length - 2];
    }
  }
  for (const [name, id] of Object.entries(swf.exports)) out.exports.push(str(name.toLowerCase()), id);

  // ---- label classes for the observation (dude label index | enemy group << 8, -1 = none)
  const { DUDE_LABELS, ENEMY_GROUPS } = require('../env_core.cjs');
  // ---- strings: lowercase ids and a content hash table
  for (let i = 0; i < strings.length; i++) str(strings[i].toLowerCase());
  let size = 1;
  while (size < strings.length * 4) size *= 2;
  out.strHash = new Array(size).fill(-1);
  let off = 0;
  const bytes = [];
  for (let i = 0; i < strings.length; i++) {
    const b = Buffer.from(strings[i], 'latin1');
    out.strOffsets.push(off);
    for (const x of b) bytes.push(x);
    off += b.length;
    out.strLower.push(strIndex.get(strings[i].toLowerCase()));
    let h = fnv(b) & (size - 1);
    while (out.strHash[h] !== -1) h = (h + 1) & (size - 1);
    out.strHash[h] = i;
  }
  out.strOffsets.push(off);
  for (let i = 0; i < strings.length; i++) {
    const d = DUDE_LABELS.indexOf(strings[i]), g = ENEMY_GROUPS[strings[i]];
    out.labelClass.push((d < 0 ? 255 : d) | ((g === undefined ? 255 : g) << 8));
  }
  while (bytes.length % 4) bytes.push(0);
  out.strBytes = Array.from(new Int32Array(Uint8Array.from(bytes).buffer));
  out.meta = [strings.length, maxId + 1, sprites.length, out.blocks.length / 2, out.funcs.length / 8, size,
    swfBytes.length, spriteIndex.get(swf.root), NAMES.length];
  const dview = new Float64Array(doubles.length);
  dview.set(doubles);
  out.doubles = Array.from(new Int32Array(dview.buffer));

  // ---- serialize: header (section count, then offset/length pairs in int32 units)
  const header = [0x44414431, SECTIONS.length];
  let pos = 2 + SECTIONS.length * 2;
  for (const s of SECTIONS) { header.push(pos, out[s].length); pos += out[s].length; }
  const all = new Int32Array(pos);
  all.set(header, 0);
  let p = header.length;
  for (const s of SECTIONS) { all.set(out[s], p); p += out[s].length; }
  return { image: Buffer.from(all.buffer), strings, stats: Object.fromEntries(SECTIONS.map(s => [s, out[s].length])) };
}

module.exports = { buildProgram, SECTIONS, CHAR, TAG, TAG_STRIDE, CHAR_STRIDE, INS_STRIDE, fnv };

if (require.main === module) {
  const [variant = 'env', output = path.join(__dirname, '..', 'assets', 'native', 'program_' + (process.argv[2] || 'env') + '.bin')] = process.argv.slice(2);
  const swf = build({ original: path.join(__dirname, '..', 'assets', 'DadNMe.swf'), variant });
  const r = buildProgram(swf);
  fs.mkdirSync(path.dirname(output), { recursive: true });
  fs.writeFileSync(output, r.image);
  console.log(output, r.image.length, JSON.stringify(r.stats));
}
