'use strict';
// Batch of Fancy Pants games behind a length-prefixed stdin/stdout protocol.
//   0 init  : u32 count, u32 autoreset, u32 maxSteps, u32 actionRepeat, u32 seedBase, u32 stallSteps, u32 rewardMode -> u32 count, obs[count]
//   1 step  : (u8 action, u8 active)[count] -> u32 count, per env: stats, final obs, u8 reset, [obs]
//   2 reset : u32 seeds[count] (0 = next episode seed) -> u32 count, obs[count]
//   3 masks : u32 env -> u32 n, u8 mask[n] for that env's current episode (frame-level input log)
const { FancyGame, OBSERVATION_DIM, STATS, STALL_STEPS, REWARD_MODES } = require('./env_core.cjs');

let games = [], autoreset = true, maxSteps = 9000, actionRepeat = 2, seedBase = 1, stallSteps = STALL_STEPS, rewardMode = 'route', episode = [];
let buffer = Buffer.alloc(0);

function nextSeed(i) {
  // Distinct, reproducible episode seeds per (seedBase, env, episode); a seed is the Ruffle page clock (ms).
  let h = (Math.imul(seedBase ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(i + 1, 0xc2b2ae35) ^ Math.imul(++episode[i], 0x27d4eb2f)) >>> 0;
  h ^= h >>> 16; h = Math.imul(h, 0x7feb352d) >>> 0; h ^= h >>> 15;
  return h || 1;
}
const obsBytes = g => Buffer.from(g.observation().buffer);
function packet(data) { const n = Buffer.alloc(4); n.writeUInt32LE(data.length); process.stdout.write(n); process.stdout.write(data); }
function run(req) {
  const cmd = req.readUInt32LE(0), chunks = [];
  if (cmd === 0) {
    const count = req.readUInt32LE(4);
    autoreset = !!req.readUInt32LE(8); maxSteps = req.readUInt32LE(12); actionRepeat = req.readUInt32LE(16); seedBase = req.readUInt32LE(20);
    stallSteps = req.length >= 28 ? req.readUInt32LE(24) : STALL_STEPS;
    rewardMode = REWARD_MODES[req.length >= 32 ? req.readUInt32LE(28) : 0];
    episode = new Array(count).fill(0);
    games = [];
    for (let i = 0; i < count; i++) games.push(new FancyGame({ seed: nextSeed(i), maxSteps, actionRepeat, stallSteps, rewardMode, logMasks: true }));
    const head = Buffer.alloc(4); head.writeUInt32LE(count); chunks.push(head);
    for (const g of games) chunks.push(obsBytes(g));
  } else if (cmd === 1) {
    const head = Buffer.alloc(4); head.writeUInt32LE(games.length); chunks.push(head);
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
    const head = Buffer.alloc(4); head.writeUInt32LE(games.length); chunks.push(head);
    for (let i = 0; i < games.length; i++) {
      const s = cmd === 2 ? req.readUInt32LE(4 + 4 * i) : 0;
      games[i].reset(s || nextSeed(i));
      chunks.push(obsBytes(games[i]));
    }
  } else if (cmd === 3) {
    const g = games[req.readUInt32LE(4)];
    const masks = Buffer.from(g.maskLog || []);
    const head = Buffer.alloc(8); head.writeUInt32LE(masks.length); head.writeUInt32LE(g.seed, 4);
    chunks.push(head, masks);
  } else throw new Error('Unknown Fancy Pants command ' + cmd);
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
      const head = Buffer.alloc(8); head.writeUInt32LE(0xffffffff); head.writeUInt32LE(data.length, 4);
      process.stdout.write(head); process.stdout.write(data);
    }
  }
});
module.exports = { OBSERVATION_DIM, STATS };
