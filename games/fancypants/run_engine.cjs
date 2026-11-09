'use strict';
// Run an instrumented Fancy Pants SWF (harness variant 'native') in the headless engine and collect
// its per-frame trace lines; the engine supplies the scripted keys and the seeded random().
const fs = require('fs');
const { parseSwf } = require('./engine/swf.cjs');
const { Player } = require('./engine/player.cjs');
const { KEY_BITS } = require('./harness.cjs');

function runSwf(bytes, { frames, seed = 1, masks = [] }) {
  const swf = parseSwf(bytes);
  const player = new Player(swf, { seed, swfBytes: bytes.length });
  for (let t = 0; t < frames; t++) {
    player.keys.clear();
    const g = player.vm.globals;
    const started = player.vm.getProp(g, 'rlStarted') === true;
    const m = (started ? masks[player.vm.getProp(g, 'rlTick') + 1] : masks[0]) || 0;
    for (const [code, bit] of KEY_BITS) if (m & (1 << bit)) player.keys.add(code);
    player.runFrame();
  }
  return { traces: player.traces, player };
}

module.exports = { runSwf };

if (require.main === module) {
  const [swfPath, framesArg, seed, maskFile] = process.argv.slice(2);
  const masks = maskFile && maskFile !== '-' ? JSON.parse(fs.readFileSync(maskFile, 'utf8')) : [];
  const { traces } = runSwf(fs.readFileSync(swfPath), { frames: Number(framesArg), seed: Number(seed || 1), masks });
  process.stdout.write(traces.filter(s => /^S\d+,/.test(s)).join('\n') + '\n');
}
