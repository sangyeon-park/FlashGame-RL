'use strict';
// Batch of one Korean flash game behind a length-prefixed stdin/stdout protocol (fancypants worker
// layout). Requests are u32 command + payload; replies are u32 length + data (0xffffffff = error).
//   0 init   : u32 count, u32 autoreset, u32 maxSteps, u32 seedBase, utf8 game id -> u32 count, obs[count]
//   1 step   : (u8 action, u8 active)[count] -> u32 count, per env: stats, final obs, u8 reset, [obs]
//   2 reset  : u32 seeds[count] (0 = next episode seed) -> u32 count, obs[count]
//   3 events : u32 env -> utf8 JSON {seed, schedule, frames} of that env's current episode (Ruffle replay)
//   4 reseed : u32 seedBase -> u32 count, obs[count] (episode counters restart)
const { KFlashEnv, loadGame } = require('./env_core.cjs');

let games = [], autoreset = true, maxSteps = 2000, seedBase = 1, episode = [], game = null;
let buffer = Buffer.alloc(0);

function nextSeed(i) {
  // Distinct, reproducible episode seeds per (seedBase, env, episode); a seed is the Ruffle page clock (ms).
  let h = (Math.imul(seedBase ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(i + 1, 0xc2b2ae35) ^ Math.imul(++episode[i], 0x27d4eb2f)) >>> 0;
  h ^= h >>> 16; h = Math.imul(h, 0x7feb352d) >>> 0; h ^= h >>> 15;
  return h || 1;
}
const obsBytes = g => Buffer.from(g.observation().buffer.slice(0));
function packet(data) { const n = Buffer.alloc(4); n.writeUInt32LE(data.length); process.stdout.write(n); process.stdout.write(data); }
function run(req) {
  const cmd = req.readUInt32LE(0), chunks = [];
  const head = n => { const b = Buffer.alloc(4); b.writeUInt32LE(n); chunks.push(b); };
  if (cmd === 0) {
    const count = req.readUInt32LE(4);
    autoreset = !!req.readUInt32LE(8); maxSteps = req.readUInt32LE(12); seedBase = req.readUInt32LE(16);
    game = loadGame(req.subarray(20).toString('utf8'));
    episode = new Array(count).fill(0);
    games = [];
    for (let i = 0; i < count; i++) games.push(new KFlashEnv(game, { seed: nextSeed(i), maxSteps, logEvents: true }));
    head(count);
    for (const g of games) chunks.push(obsBytes(g));
  } else if (cmd === 1) {
    head(games.length);
    for (let i = 0; i < games.length; i++) {
      const g = games[i], action = req[4 + 2 * i], active = !!req[5 + 2 * i];
      let reward = 0;
      if (active && !g.done) reward = g.step(action).reward;
      const stats = g.stats(reward);
      if (!active) stats[1] = stats[2] = 0;
      const reset = active && g.done && autoreset;
      chunks.push(Buffer.from(stats.buffer), obsBytes(g), Buffer.from([+reset]));
      if (reset) { g.reset(nextSeed(i)); chunks.push(obsBytes(g)); }
    }
  } else if (cmd === 2 || cmd === 4) {
    if (cmd === 4) { seedBase = req.readUInt32LE(4); episode.fill(0); }
    head(games.length);
    for (let i = 0; i < games.length; i++) {
      const s = cmd === 2 ? req.readUInt32LE(4 + 4 * i) : 0;
      games[i].reset(s || nextSeed(i));
      chunks.push(obsBytes(games[i]));
    }
  } else if (cmd === 3) {
    const g = games[req.readUInt32LE(4)];
    chunks.push(Buffer.from(JSON.stringify({ seed: g.seed, frames: g.frames, sync_env_frame: g.syncFrame, schedule: g.schedule() }), 'utf8'));
  } else throw new Error('Unknown kflash command ' + cmd);
  packet(Buffer.concat(chunks));
}
process.stdin.on('data', part => {
  buffer = Buffer.concat([buffer, part]);
  while (buffer.length >= 4) {
    const n = buffer.readUInt32LE(0);
    if (buffer.length < 4 + n) return;
    const request = buffer.subarray(4, 4 + n);
    buffer = buffer.subarray(4 + n);
    try { run(request); } catch (e) {
      const data = Buffer.from(String(e.stack || e));
      const h = Buffer.alloc(8); h.writeUInt32LE(0xffffffff); h.writeUInt32LE(data.length, 4);
      process.stdout.write(h); process.stdout.write(data);
    }
  }
});
