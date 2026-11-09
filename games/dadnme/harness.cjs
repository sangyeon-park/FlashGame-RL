'use strict';
// Builds instrumented copies of DadNMe.swf for lockstep comparison with Ruffle.
//   variant 'ruffle': random() -> seeded Flash AvmRng in AS1, Key.isDown -> scripted input
//   variant 'native': only the trace hook; the engine supplies keys and the seeded RNG
//   variant 'env':    the training start (same level entry as 'native', no trace)
// Both enter root frame 3 ("level1") once every frame is loaded, then trace one state line per frame
// from _root.onEnterFrame (input frame j = j-th frame after the level start).
const fs = require('fs');
const path = require('path');
const W = require('./swf_write.cjs');

const KEY_BITS = [[65, 0], [83, 1], [37, 2], [38, 3], [39, 4], [40, 5]];

const FIELDS = [
  ['game', '_x'], ['game', '_y'],
  ...['_x', '_y', '_xscale', '_currentframe', 'x', 'y', 'health', 'rage', 'dashing', 'alive', 'nohit'].map(f => ['game', 'dude1', f]),
  ...['checkpoint', 'kills', 'kills_goal', 'total_kids', 'combo_count', 'current_fx', 'current_shadow'].map(f => ['game', f]),
  ['game', 'limit_bottomright', 'x'], ['game', 'limit_topleft', 'x'],
];
for (let i = 1; i <= 8; i++) for (const f of ['_x', '_y', '_currentframe', 'health', 'x', 'y']) FIELDS.push(['game', 'kid' + i, f]);
FIELDS.push(['_global', 'rlCalls'], ['_currentframe']);

function pushPath(a, p) {
  if (p[0] === '_global') { a.push('_global').getVar(); p = p.slice(1); }
  else a.push('_root').getVar();
  for (const name of p) a.push(name).getMember();
}

function harnessCode({ variant, seed, masks, realKeys = false, fields = FIELDS }) {
  const a = new W.Asm();
  const setGlobal = (name, emitValue) => { a.push('_global').getVar().push(name); emitValue(); a.setMember(); };
  setGlobal('rlCalls', () => a.push(0));
  setGlobal('rlTick', () => a.push(0));
  if (variant === 'ruffle') {
    setGlobal('rlU', () => a.push(seed >>> 0));
    const input = masks.map(m => String.fromCharCode(48 + m)).join('');
    setGlobal('rlInput', () => {
      const chunk = 60000;
      a.push(input.slice(0, chunk));
      for (let i = chunk; i < input.length; i += chunk) a.push(input.slice(i, i + chunk)).add2();
    });
    // _global.rlRandom(n): avmplus RandomFastNext + RandomPureHasher, then % n as in ActionRandomNumber.
    setGlobal('rlRandom', () => {
      const f = new W.Asm();
      const R = n => ({ r: n });
      const imul = (x, y, out) => {
        f.push(R(x), 16).ushr().push(0xffff).bitAnd().storeReg(6).pop();
        f.push(R(x), 0xffff).bitAnd().storeReg(7).pop();
        f.push(R(y), 16).ushr().push(0xffff).bitAnd().storeReg(8).pop();
        f.push(R(y), 0xffff).bitAnd().storeReg(9).pop();
        f.push(R(7), R(9)).mul();
        f.push(R(6), R(9)).mul().push(R(7), R(8)).mul().add2().push(16).shl();
        f.add2().push(0).bitOr().storeReg(out).pop();
      };
      f.push('_global').getVar().push('rlU').getMember().storeReg(2).pop();
      f.push(R(2), 1).bitAnd().if('odd');
      f.push(R(2), 1).ushr().storeReg(2).pop().jump('done');
      f.label('odd').push(R(2), 1).ushr().push(0x48000000).bitXor().storeReg(2).pop();
      f.label('done');
      f.push('_global').getVar().push('rlU', R(2)).setMember();
      f.push(R(2), 71).mul().push(0).bitOr().storeReg(3).pop();
      f.push(R(3), 13).shl().push(R(3)).bitXor().push(R(3), 21).shr().sub().push(0).bitOr().storeReg(5).pop();
      imul(5, 5, 4);
      f.push(R(4), 15731).mul().push(0).bitOr().storeReg(4).pop();
      f.push(R(4), 789221).add2().push(0).bitOr().storeReg(4).pop();
      imul(4, 5, 4);
      f.push(R(4), 1376312589).add2().push(0).bitOr().storeReg(4).pop();
      f.push(R(4), 0x7fffffff).bitAnd().storeReg(4).pop();
      f.push(R(4), R(5)).add2().push(0).bitOr().storeReg(4).pop();
      f.push(R(4), 13).shl().push(R(4)).bitXor().push(R(4), 21).shr().sub().push(0).bitOr().storeReg(4).pop();
      f.push(R(4), 0x7fffffff).bitAnd().storeReg(4).pop();
      f.push('_global').getVar().push('rlCalls').push('_global').getVar().push('rlCalls').getMember().increment().setMember();
      f.push(R(1)).toInteger().storeReg(3).pop();
      f.push(R(3), 0).greater().not().if('zero');
      f.push(R(4), R(3)).mod().ret();
      f.label('zero').push(0).ret();
      a.fn2([[1, 'n']], 10, 0x2a, f);
    });
    if (!realKeys) {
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
  }
  // Ticker: a 2-frame clip whose _currentframe flips at every timeline advance.
  a.push(9999, 'rlTicker', 'rlTicker', 3, '_root').getVar().push('attachMovie').callMethod().pop();
  a.push('_global').getVar().push('rlPhase').push('_root').getVar().push('rlTicker').getMember().push('_currentframe').getMember().setMember();
  // _root.onEnterFrame: advance the input frame and trace the state line.
  a.push('_root').getVar().push('onEnterFrame');
  {
    const f = new W.Asm();
    // Wait until Ruffle's streaming preload has every frame, then enter the level once.
    f.push('_global').getVar().push('rlStarted').getMember().if('run');
    f.push('_root').getVar().push('_framesloaded').getMember().push(6).less2().if('wait');
    f.push(3, 1, '_root').getVar().push('gotoAndStop').callMethod().pop();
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

function build({ original, output, variant, seed = 1, masks = [], realKeys = false, fields = FIELDS }) {
  const swf = W.readSwf(fs.readFileSync(original));
  if (variant === 'ruffle') {
    const call = Buffer.concat([new W.Asm().push(1, 'rlRandom').build(), Buffer.from([0x3d])]);
    W.mapActionBlocks(swf.tags, swf.version, actions => W.rewriteActions(actions, op => (op === 0x30 ? [call] : null)));
  }
  let maxId = 0;
  const scan = tags => { for (const t of tags) { if (t.code !== 0 && t.code !== 1 && t.body.length >= 2 && [2, 22, 32, 39, 46, 14, 6, 20, 21, 35, 36, 34, 37, 11, 33, 10, 48].includes(t.code)) maxId = Math.max(maxId, t.body.readUInt16LE(0)); if (t.children) scan(t.children); } };
  scan(swf.tags);
  const tickerId = maxId + 1;
  const ticker = { code: 39, spriteId: tickerId, frameCount: 2, children: [{ code: 1, body: Buffer.alloc(0) }, { code: 1, body: Buffer.alloc(0) }, { code: 0, body: Buffer.alloc(0) }] };
  const exportBody = Buffer.concat([Buffer.from([1, 0, tickerId & 255, tickerId >> 8]), Buffer.from('rlTicker\0', 'latin1')]);
  const doIndex = swf.tags.findIndex(t => t.code === 12);
  const firstShow = swf.tags.findIndex(t => t.code === 1);
  if (doIndex < 0 || doIndex > firstShow) throw new Error('root frame 1 DoAction not found');
  const original1 = swf.tags[doIndex].body;
  const code = harnessCode({ variant, seed, masks, realKeys, fields });
  swf.tags[doIndex].body = Buffer.concat([code, original1]);
  swf.tags.splice(doIndex, 0, ticker, { code: 56, body: exportBody });
  const out = W.writeSwf(swf, false);
  if (output) { fs.mkdirSync(path.dirname(output), { recursive: true }); fs.writeFileSync(output, out); }
  return out;
}

module.exports = { build, FIELDS, KEY_BITS };

if (require.main === module) {
  const [original, output, variant, seed, maskFile] = process.argv.slice(2);
  const masks = maskFile ? JSON.parse(fs.readFileSync(maskFile, 'utf8')) : [];
  build({ original, output, variant, seed: Number(seed || 1), masks });
}
