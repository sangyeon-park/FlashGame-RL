'use strict';
// Builds instrumented copies of FancyPants.swf for lockstep comparison with Ruffle (same scheme
// as games/dadnme/harness.cjs):
//   variant 'ruffle': Key.isDown -> scripted input
//   variant 'native': only the trace hook; the engine supplies the keys
// random() is not rewritten (the obfuscated code hides calls inside other actions): Ruffle seeds its
// AvmRng from the page clock, which ruffle_trace.py pins, and the engine uses the same seed.
// Once every frame is loaded the harness presses the preloader's play button (its on(press) action
// is `_root.gotoAndStop(2)`); input frame j is the j-th frame after that. The game owns
// _root.onEnterFrame, so ticking and tracing run from the rlTicker clip's own onEnterFrame.
const fs = require('fs');
const path = require('path');
const W = require('./engine/swf_write.cjs');

// Left, up (doors), right, down (duck/roll), S (jump).
const KEY_BITS = [[37, 0], [38, 1], [39, 2], [40, 3], [83, 4]];

const CHAR = ['_x', '_y', '_rotation', '_xscale', '_alpha', '_currentframe', 'moveRL', 'moveUD', 'jumprot', 'OnPlatNum', 'SisDown', 'hurting'];
const FIELDS = [
  ['_x'], ['_y'], ['_currentframe'], ['LevelLoaded'], ['Health'], ['Lives'], ['Squiggles'], ['Score'], ['frameCounter'],
  ...CHAR.map(f => ['Char', f]),
];
for (let i = 0; i < 10; i++) for (const f of ['_x', '_y', '_currentframe', 'moveRL', 'moveUD']) FIELDS.push(['BLayer', 'Baddie' + i, f]);

function pushPath(a, p) {
  if (p[0] === '_global') { a.push('_global').getVar(); p = p.slice(1); }
  else a.push('_root').getVar();
  for (const name of p) a.push(name).getMember();
}

function harnessCode({ variant, masks, fields = FIELDS }) {
  const a = new W.Asm();
  const setGlobal = (name, emitValue) => { a.push('_global').getVar().push(name); emitValue(); a.setMember(); };
  setGlobal('rlTick', () => a.push(0));
  if (variant === 'ruffle') {
    const input = masks.map(m => String.fromCharCode(48 + m)).join('');
    setGlobal('rlInput', () => {
      const chunk = 60000;
      a.push(input.slice(0, chunk));
      for (let i = chunk; i < input.length; i += chunk) a.push(input.slice(i, i + chunk)).add2();
    });
    // _global.Key = {isDown: k -> input mask bit of the current player frame} (Key.isDown itself is READ_ONLY).
    a.push('_global').getVar().push('Key').push('isDown');
    {
      const f = new W.Asm();
      const R = n => ({ r: n });
      f.push('_global').getVar().push('rlTick').getMember().storeReg(2).pop();
      f.push('_root').getVar().push('rlTicker').getMember().push('_currentframe').getMember();
      f.push('_global').getVar().push('rlPhase').getMember().equals2().if('same');
      f.push(R(2), 1).add2().storeReg(3).pop().jump('have');
      f.label('same').push(R(2)).storeReg(3).pop();
      f.label('have');
      f.push(R(3), 1, '_global').getVar().push('rlInput').getMember().push('charCodeAt').callMethod();
      f.push(48).sub().storeReg(2).pop();
      for (const [code, bit] of KEY_BITS) f.push(R(1), code).equals2().if('k' + bit);
      f.push(false).ret();
      for (const [, bit] of KEY_BITS) f.label('k' + bit).push(bit).storeReg(4).pop().jump('test');
      f.label('test').push(R(2), R(4)).shr().push(1).bitAnd().push(1).equals2().ret();
      a.fn2([[1, 'k']], 5, 0x2a, f);
    }
    a.push(1).op(0x43).setMember();
  }
  // Ticker: a 2-frame clip whose _currentframe flips at every timeline advance.
  a.push(9999, 'rlTicker', 'rlTicker', 3, '_root').getVar().push('attachMovie').callMethod().pop();
  a.push('_global').getVar().push('rlPhase').push('_root').getVar().push('rlTicker').getMember().push('_currentframe').getMember().setMember();
  // rlTicker.onEnterFrame: start the game once, then advance the input frame and trace the state line.
  a.push('_root').getVar().push('rlTicker').getMember().push('onEnterFrame');
  {
    const f = new W.Asm();
    f.push('_global').getVar().push('rlStarted').getMember().if('run');
    f.push('_root').getVar().push('_framesloaded').getMember().push(4).less2().if('wait');
    f.push(2, 1, '_root').getVar().push('gotoAndStop').callMethod().pop();
    f.push('_global').getVar().push('rlStarted', true).setMember();
    f.push('_global').getVar().push('rlTick', 0).setMember();
    f.push('_global').getVar().push('rlPhase').push('_root').getVar().push('rlTicker').getMember().push('_currentframe').getMember().setMember();
    f.label('wait').push(undefined).ret();
    f.label('run');
    f.push('_global').getVar().push('rlTick').push('_global').getVar().push('rlTick').getMember().increment().setMember();
    f.push('_global').getVar().push('rlPhase').push('_root').getVar().push('rlTicker').getMember().push('_currentframe').getMember().setMember();
    if (variant !== 'env') {
      f.push('S').push('_global').getVar().push('rlTick').getMember().add2();
      for (const p of fields) { f.push(',').add2(); pushPath(f, p); f.add2(); }
      f.trace();
    }
    a.fn2([], 1, 0x2a, f);
  }
  a.setMember();
  return a.build();
}

function build({ original, output, variant, masks = [], fields = FIELDS }) {
  const swf = W.readSwf(fs.readFileSync(original));
  let maxId = 0;
  const scan = tags => {
    for (const t of tags) {
      if (t.code !== 0 && t.code !== 1 && t.body.length >= 2 && [2, 22, 32, 83, 39, 46, 84, 14, 6, 20, 21, 35, 36, 34, 37, 11, 33, 10, 48, 75].includes(t.code)) maxId = Math.max(maxId, t.body.readUInt16LE(0));
      if (t.children) scan(t.children);
    }
  };
  scan(swf.tags);
  const tickerId = maxId + 1;
  const ticker = { code: 39, spriteId: tickerId, frameCount: 2, children: [{ code: 1, body: Buffer.alloc(0) }, { code: 1, body: Buffer.alloc(0) }, { code: 0, body: Buffer.alloc(0) }] };
  const exportBody = Buffer.concat([Buffer.from([1, 0, tickerId & 255, tickerId >> 8]), Buffer.from('rlTicker\0', 'latin1')]);
  const doIndex = swf.tags.findIndex(t => t.code === 12);
  const firstShow = swf.tags.findIndex(t => t.code === 1);
  if (doIndex < 0 || doIndex > firstShow) throw new Error('root frame 1 DoAction not found');
  const original1 = swf.tags[doIndex].body;
  const code = harnessCode({ variant, masks, fields });
  swf.tags[doIndex].body = Buffer.concat([code, original1]);
  swf.tags.splice(doIndex, 0, ticker, { code: 56, body: exportBody });
  const out = W.writeSwf(swf, false);
  if (output) { fs.mkdirSync(path.dirname(output), { recursive: true }); fs.writeFileSync(output, out); }
  return out;
}

module.exports = { build, FIELDS, KEY_BITS };

if (require.main === module) {
  const [original, output, variant, maskFile] = process.argv.slice(2);
  const masks = maskFile ? JSON.parse(fs.readFileSync(maskFile, 'utf8')) : [];
  build({ original, output, variant, masks });
}
