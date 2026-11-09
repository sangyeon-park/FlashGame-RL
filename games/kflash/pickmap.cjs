'use strict';
// Developer tool: drive a SWF with a short mouse script and print the clickable regions (mouse pick
// map with requireButtonMode, 2 px grid) at each "map" step.
//   node pickmap.cjs <swf> '<script>'
// script steps separated by ';':  f N (run N frames) | until F (run until root frame F) |
//   c X Y (click: move, frame, down, frame, up, frame) | map (print regions) | root (print root frame)
const fs = require('fs');
const { parseSwf } = require('./engine/swf.cjs');
const { Player } = require('./engine/player.cjs');

function regions(p) {
  const pathOf = o => { const a = []; for (let n = o; n && !n.isLevel; n = n.parent) a.unshift((n.name || '?') + (n.character && n.character.type === 'button' ? '#' + n.id : '')); return a.join('.'); };
  const boxes = new Map();
  const save = [p.mouse.x, p.mouse.y];
  for (let y = 0; y < p.swf.stage.yMax / 20; y += 2) for (let x = 0; x < p.swf.stage.xMax / 20; x += 2) {
    p.mouse.x = x * 20; p.mouse.y = y * 20;
    const o = p.runMousePick(true);
    if (!o) continue;
    const k = pathOf(o);
    const b = boxes.get(k) || { x0: 1e9, y0: 1e9, x1: -1e9, y1: -1e9, n: 0, sx: 0, sy: 0 };
    b.x0 = Math.min(b.x0, x); b.y0 = Math.min(b.y0, y); b.x1 = Math.max(b.x1, x); b.y1 = Math.max(b.y1, y); b.n++; b.sx += x; b.sy += y;
    boxes.set(k, b);
  }
  [p.mouse.x, p.mouse.y] = save;
  return [...boxes].map(([k, b]) => `${k.padEnd(44)} x ${b.x0}-${b.x1} y ${b.y0}-${b.y1} center ${Math.round(b.sx / b.n)},${Math.round(b.sy / b.n)} area ${b.n * 4}`);
}

function run(swfPath, script, log = console.log) {
  const p = new Player(parseSwf(fs.readFileSync(swfPath)), { seed: 1 });
  p.onTrace = s => log('  trace: ' + s);
  for (const step of script.split(';').map(s => s.trim()).filter(Boolean)) {
    const [cmd, ...a] = step.split(/\s+/);
    if (cmd === 'f') for (let i = 0; i < Number(a[0]); i++) p.runFrame();
    else if (cmd === 'until') { let n = 0; while (p.root.currentFrame !== Number(a[0]) && n++ < 5000) p.runFrame(); log(`root ${p.root.currentFrame} after ${n} frames`); }
    else if (cmd === 'c') { const x = Number(a[0]), y = Number(a[1]); p.mouseMove(x, y); p.runFrame(); p.mouseDown(x, y); p.runFrame(); p.mouseUp(x, y); p.runFrame(); }
    else if (cmd === 'map') { log(`-- map at root frame ${p.root.currentFrame}`); regions(p).forEach(r => log('  ' + r)); }
    else if (cmd === 'root') log(`root frame ${p.root.currentFrame}`);
    else throw new Error('bad step ' + step);
  }
  return p;
}

module.exports = { run, regions };
if (require.main === module) run(process.argv[2], process.argv[3]);
