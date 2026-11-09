'use strict';
// Builds an instrumented copy of a game SWF for lockstep comparison between the headless engine and
// Ruffle web. Input is NOT scripted: both sides receive real mouse events between frames. The only
// addition is a ticker clip (an exported 2-frame sprite attached from a new root frame-1 DoAction at
// depth 9999) whose onEnterFrame reports one state line per frame through
//   fscommand("rl", "S<tick>,<field>,<field>,...")
// which Ruffle web delivers synchronously to the page's FSCommand handler and the engine to
// Player.onFSCommand. Only SWF6-safe actions are emitted (DefineFunction v1, no registers).
const fs = require('fs');
const path = require('path');
const W = require('./engine/swf_write.cjs');

function pushPath(a, p) {
  if (p[0] === '#getTimer') { a.op(0x34); return; }   // getTimer() (ActionGetTime)
  if (p[0] === '_global') { a.push('_global').getVar(); p = p.slice(1); }
  else a.push('_root').getVar();
  for (const name of p) a.push(name).getMember();
}

// DefineFunction (0x9b): name, params, body.
function defineFunction(a, name, params, body) {
  const code = body.build();
  const parts = [Buffer.from(name + '\0', 'latin1')];
  const n = Buffer.alloc(2); n.writeUInt16LE(params.length, 0); parts.push(n);
  for (const p of params) parts.push(Buffer.from(p + '\0', 'latin1'));
  const s = Buffer.alloc(2); s.writeUInt16LE(code.length, 0); parts.push(s);
  a.op(0x9b, Buffer.concat(parts));
  return a.raw(code);
}

function harnessCode(fields) {
  const a = new W.Asm();
  a.push('_global').getVar().push('rlTick', 0).setMember();
  a.push(9999, 'rlTicker', 'rlTicker', 3, '_root').getVar().push('attachMovie').callMethod().pop();
  a.push('_root').getVar().push('rlTicker').getMember().push('onEnterFrame');
  {
    const f = new W.Asm();
    f.push('_global').getVar().push('rlTick').push('_global').getVar().push('rlTick').getMember().increment().setMember();
    f.push('FSCommand:rl');
    f.push('S').push('_global').getVar().push('rlTick').getMember().add2();
    for (const p of fields) { f.push(',').add2(); pushPath(f, p); f.add2(); }
    f.op(0x9a, Buffer.from([0]));   // GetURL2: url = FSCommand:rl, target = the line
    defineFunction(a, '', [], f);
  }
  a.setMember();
  return a.build();
}

// SWF4/5 movies: Ruffle fires no event methods (onEnterFrame) before SWF6 and resolves no `_root` /
// `_global` before SWF5/6 (stage_object.rs resolve_path_property), so the ticker is a 2-frame sprite
// placed by the timeline whose frames both carry the report, written with SWF4 actions only: slash-path
// variables (GetVariable "/clip:var"), GetProperty with a slash target, StringAdd, Add and string pushes.
// The counter is the root variable rlTick (undefined + 1 = 1 before SWF7).
const PROPERTY_INDEX = ['_x', '_y', '_xscale', '_yscale', '_currentframe', '_totalframes', '_alpha', '_visible', '_width',
  '_height', '_rotation', '_target', '_framesloaded', '_name', '_droptarget', '_url', '_highquality', '_focusrect',
  '_soundbuftime', '_quality', '_xmouse', '_ymouse'];
function pushFieldSwf4(a, p) {
  if (p[0] === '#getTimer') { a.op(0x34); return; }
  const last = p[p.length - 1], target = '/' + p.slice(0, -1).join('/');
  const prop = PROPERTY_INDEX.indexOf(last.toLowerCase());
  if (prop >= 0) a.push(target, String(prop)).op(0x22);      // GetProperty
  else a.push(target + ':' + last).getVar();
}
function reportSwf4(fields) {
  const a = new W.Asm();
  a.push('/:rlTick', '/:rlTick').getVar().push('1').op(0x0a).setVar();   // Add (SWF4 numeric)
  a.push('FSCommand:rl', 'S', '/:rlTick').getVar().op(0x21);              // StringAdd
  for (const p of fields) { a.push(',').op(0x21); pushFieldSwf4(a, p); a.op(0x21); }
  a.op(0x9a, Buffer.from([0]));
  return a.build();
}
function placeObject2(depth, id, name) {
  const b = Buffer.alloc(5); b[0] = 0x22; b.writeUInt16LE(depth, 1); b.writeUInt16LE(id, 3);   // HasName | HasCharacter
  return { code: 26, body: Buffer.concat([b, Buffer.from(name + '\0', 'latin1')]) };
}

function build({ original, output, fields }) {
  const swf = W.readSwf(fs.readFileSync(original));
  let maxId = 0;
  const scan = tags => {
    for (const t of tags) {
      if (t.code !== 0 && t.code !== 1 && t.body.length >= 2 && [2, 22, 32, 83, 39, 46, 84, 14, 6, 20, 21, 35, 36, 34, 7, 37, 11, 33, 10, 48, 75].includes(t.code)) maxId = Math.max(maxId, t.body.readUInt16LE(0));
      if (t.children) scan(t.children);
    }
  };
  scan(swf.tags);
  const tickerId = maxId + 1;
  if (swf.version < 6) {
    // The ticker joins at root frame 2 (its frame-1 report is the first line, S1, as with onEnterFrame).
    const report = reportSwf4(fields);
    const ticker = { code: 39, spriteId: tickerId, frameCount: 2, children: [{ code: 12, body: report }, { code: 1, body: Buffer.alloc(0) },
      { code: 12, body: report }, { code: 1, body: Buffer.alloc(0) }, { code: 0, body: Buffer.alloc(0) }] };
    const shows = swf.tags.map((t, i) => t.code === 1 ? i : -1).filter(i => i >= 0);
    if (shows.length < 2) throw new Error('need two root frames');
    swf.tags.splice(shows[1], 0, placeObject2(9999, tickerId, 'rlTicker'));
    swf.tags.splice(shows[0], 0, ticker);
    const out = W.writeSwf(swf, false);
    if (output) { fs.mkdirSync(path.dirname(output), { recursive: true }); fs.writeFileSync(output, out); }
    return out;
  }
  const ticker = { code: 39, spriteId: tickerId, frameCount: 2, children: [{ code: 1, body: Buffer.alloc(0) }, { code: 1, body: Buffer.alloc(0) }, { code: 0, body: Buffer.alloc(0) }] };
  const exportBody = Buffer.concat([Buffer.from([1, 0, tickerId & 255, tickerId >> 8]), Buffer.from('rlTicker\0', 'latin1')]);
  const firstShow = swf.tags.findIndex(t => t.code === 1);
  if (firstShow < 0) throw new Error('no ShowFrame');
  const code = harnessCode(fields);
  // Root frame 1: the ticker definition + export, then a DoAction placed before the first ShowFrame
  // (after the frame's own placements and actions).
  swf.tags.splice(firstShow, 0, { code: 12, body: code });
  const firstDefine = swf.tags.findIndex(t => [2, 22, 32, 83, 39, 46, 84, 14, 6, 20, 21, 35, 36, 34, 7, 37, 11, 33, 10, 48, 75, 26, 4, 70, 12].includes(t.code));
  swf.tags.splice(firstDefine, 0, ticker, { code: 56, body: exportBody });
  const out = W.writeSwf(swf, false);
  if (output) { fs.mkdirSync(path.dirname(output), { recursive: true }); fs.writeFileSync(output, out); }
  return out;
}

module.exports = { build };

// node harness.cjs <game id> <output.swf>  (the game module's swf and FIELDS)
if (require.main === module) {
  const [id, output] = process.argv.slice(2);
  const game = require(`../${id}/game.cjs`);
  build({ original: game.swf, output, fields: game.FIELDS });
  console.log(`wrote ${output} (${fs.statSync(output).size} bytes, ${game.FIELDS.length} fields)`);
}
