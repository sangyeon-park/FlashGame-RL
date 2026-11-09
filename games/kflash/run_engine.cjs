'use strict';
// Run an instrumented SWF (games/kflash/harness.cjs) in the headless engine with a mouse schedule
// and print its trace lines.
//   node run_engine.cjs <swf> <ticks> <schedule.json|-> [out|-] [syncFrame] [clockMs] [launchTicks] [imports.json] [dateMode]
// schedule: {"<tick>": [["move", x, y], ["down", x, y], ["up", x, y]], ...}; the events of tick t
// are delivered after the frame that reported S<t> and before the next frame.
// syncFrame (optional): ticks count from the first line whose root frame (field 1) is >= syncFrame,
// renumbered from S0. Ruffle streams a movie in while it plays, so a preloader may hold the root for
// a few frames that the engine (everything loaded at once) never waits; both sides align there.
// clockMs: the page clock that seeds AVM1 random() (Ruffle: timestamp micros as u32).
const fs = require('fs');
const { parseSwf } = require('./engine/swf.cjs');
const { Player } = require('./engine/player.cjs');
const { rngSeed } = require('./env_core.cjs');

function rootFrame(line) { const a = line.indexOf(','), b = line.indexOf(',', a + 1); return Number(line.slice(a + 1, b)); }
function renumber(line, base) { return 'S' + (Number(line.slice(1, line.indexOf(','))) - base) + line.slice(line.indexOf(',')); }

// launchTicks: Ruffle ticks before the first frame (page clock for getTimer and timers, see Player);
// imports: {url: local SWF path} for ImportAssets.
function run(swfBytes, ticks, schedule, { syncFrame = 0, clockMs = 1, launchTicks = 0, imports = null, dateMode = 'pinned', maxFrames = ticks * 4 + 2000 } = {}) {
  const loadImport = imports ? url => { if (!imports[url]) throw new Error('no local copy of ' + url); return fs.readFileSync(imports[url]); } : null;
  const player = new Player(parseSwf(swfBytes), { seed: rngSeed(clockMs), swfBytes: swfBytes.length, clockMs, launchTicks, loadImport, dateMode });
  const raw = [];
  let base = syncFrame ? null : 0;
  player.onFSCommand = (cmd, args) => { if (cmd === 'rl') raw.push(args); };
  const apply = tick => {
    for (const [type, x, y] of schedule[String(tick)] || []) {
      if (type === 'keydown') player.keyDown(x);
      else if (type === 'keyup') player.keyUp(x);
      else if (type === 'move') player.mouseMove(x, y);
      else if (type === 'down') player.mouseDown(x, y);
      else if (type === 'up') player.mouseUp(x, y);
      else throw new Error('bad event ' + type);
    }
  };
  if (base === 0) apply(0);
  for (let f = 0; f < maxFrames && (base === null || raw.length - base < ticks); f++) {
    const before = raw.length;
    player.runFrame();
    if (raw.length > before + 1) throw new Error('two trace lines in one frame');
    if (raw.length === before) continue;
    const t = raw.length;   // the new line is S<t>
    if (base === null && rootFrame(raw[t - 1]) >= syncFrame) base = t;
    if (base !== null) apply(t - base);
  }
  const lines = base === null ? [] : raw.slice(base === 0 ? 0 : base - 1).map(l => renumber(l, base)).slice(0, ticks);
  return { lines, player };
}

module.exports = { run, rootFrame, renumber };

if (require.main === module) {
  const [swf, ticks, scheduleFile, out, syncFrame, clockMs, launchTicks, importsFile, dateMode] = process.argv.slice(2);
  const schedule = !scheduleFile || scheduleFile === '-' ? {} : JSON.parse(fs.readFileSync(scheduleFile, 'utf8'));
  const imports = importsFile && importsFile !== '-' ? JSON.parse(fs.readFileSync(importsFile, 'utf8')) : null;
  const { lines } = run(fs.readFileSync(swf), Number(ticks), schedule, { syncFrame: Number(syncFrame || 0), clockMs: Number(clockMs || 1),
    launchTicks: Number(launchTicks || 0), imports: importsFile && importsFile !== '-' ? imports : null, dateMode: dateMode || 'pinned' });
  const text = lines.join('\n') + '\n';
  if (!out || out === '-') process.stdout.write(text); else fs.writeFileSync(out, text);
}
