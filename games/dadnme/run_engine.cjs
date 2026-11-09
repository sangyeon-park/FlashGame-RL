'use strict';
// Run an instrumented Dad 'n Me SWF in the headless engine and collect its per-frame trace lines.
const fs = require('fs');
const { parseSwf } = require('./swf.cjs');
const { Player } = require('./player.cjs');
const { KEY_BITS } = require('./harness.cjs');

function runSwf(bytes, { frames, seed = 1, masks = [], native = false }) {
  const swf = parseSwf(bytes);
  const player = new Player(swf, { seed, swfBytes: bytes.length });
  if (native) {
    player.rng.onCall = calls => player.vm.setProp(player.vm.globals, 'rlCalls', calls);
  }
  for (let t = 0; t < frames; t++) {
    if (native) {
      player.keys.clear();
      const g = player.vm.globals;
      const started = player.vm.getProp(g, 'rlStarted') === true;
      const m = (started ? masks[player.vm.getProp(g, 'rlTick') + 1] : masks[0]) || 0;
      for (const [code, bit] of KEY_BITS) if (m & (1 << bit)) player.keys.add(code);
    }
    player.runFrame();
  }
  return { traces: player.traces, player };
}

module.exports = { runSwf };

if (require.main === module) {
  const [swfPath, framesArg, seed, maskFile, mode] = process.argv.slice(2);
  const masks = maskFile && maskFile !== '-' ? JSON.parse(fs.readFileSync(maskFile, 'utf8')) : [];
  const { traces } = runSwf(fs.readFileSync(swfPath), { frames: Number(framesArg), seed: Number(seed || 1), masks, native: mode === 'native' });
  process.stdout.write(traces.join('\n') + '\n');
}
