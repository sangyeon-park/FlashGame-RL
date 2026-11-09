// Pikachu Volleyball: AI vs AI statistics on the pinned reverse-engineered physics.
// Usage: node pikachu_experiments.mjs <rallies> <variant:original|symmetric>
import { readFileSync, writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const upstream = join(here, '../../games/pikachu_volleyball/assets/upstream');
const rallies = Number(process.argv[2] || 200000);
const variant = process.argv[3] || 'original';

let source = readFileSync(join(upstream, 'physics.js'), 'utf8');
if (variant === 'symmetric') {
  // Right wall moved from 432 to 412 for the real ball and every prediction.
  const wall = /(future(?:Copy)?BallX > )GROUND_WIDTH\)/g;
  const before = (source.match(wall) || []).length;
  source = source.replace(wall, '$1(GROUND_WIDTH - BALL_RADIUS))');
  if (before !== 3) throw new Error('expected 3 wall tests, got ' + before);
}
const dir = mkdtempSync(join(tmpdir(), 'pika-'));
writeFileSync(join(dir, 'physics.mjs'), source.replace("from './rand.js'", "from './rand.mjs'"));
writeFileSync(join(dir, 'rand.mjs'), readFileSync(join(upstream, 'rand.js'), 'utf8'));
const { PikaPhysics } = await import(pathToFileURL(join(dir, 'physics.mjs')).href);
const { setCustomRng } = await import(pathToFileURL(join(dir, 'rand.mjs')).href);

let a = 0x12345678 >>> 0;
setCustomRng(() => {
  a ^= a << 13; a >>>= 0; a ^= a >>> 17; a ^= a << 5; a >>>= 0;
  return a / 4294967296;
});

const makeInput = () => ({ xDirection: 0, yDirection: 0, powerHit: 0 });
const inputs = [makeInput(), makeInput()];
const physics = new PikaPhysics(true, true);

const stats = {
  variant, rallies,
  wins: { left: 0, right: 0 },
  byServer: { left: { serves: 0, serverWins: 0 }, right: { serves: 0, serverWins: 0 } },
  frames: 0, hyperFrames: 0, hyperRallies: 0, powerHitBallFrames: 0,
  longest: 0, truncated: 0, lengthBuckets: {},
  landingPredictions: 0, landingWrong: 0, landingSide: { left: 0, right: 0 },
  boldness: {},
  landingX: { min: 1e9, max: -1e9, beyondPlayerReachRight: 0 },
};

const CAP = 15000;
let serverIsRight = false;
for (let r = 0; r < rallies; r++) {
  physics.player1.initializeForNewRound();
  physics.player2.initializeForNewRound();
  physics.ball.initializeForNewRound(serverIsRight);
  const b1 = physics.player1.computerBoldness, b2 = physics.player2.computerBoldness;
  const ball = physics.ball;
  let frames = 0, sawHyper = false, ended = false;
  while (frames < CAP) {
    const lastExpected = ball.expectedLandingPointX;
    const touched = physics.runEngineForNextFrame(inputs);
    frames++;
    if (ball.rotation === 5) { stats.hyperFrames++; sawHyper = true; }
    if (ball.isPowerHit) stats.powerHitBallFrames++;
    if (touched) {
      ended = true;
      stats.landingPredictions++;
      if (lastExpected !== ball.x) stats.landingWrong++;
      break;
    }
  }
  stats.frames += frames;
  if (sawHyper) stats.hyperRallies++;
  stats.longest = Math.max(stats.longest, frames);
  const bucket = frames < 100 ? '<100' : frames < 200 ? '100-199' : frames < 400 ? '200-399' : frames < 800 ? '400-799' : frames < 1600 ? '800-1599' : '1600+';
  stats.lengthBuckets[bucket] = (stats.lengthBuckets[bucket] || 0) + 1;
  if (!ended) { stats.truncated++; continue; }
  const rightWon = ball.x < 216; // ball landed on the left court
  if (rightWon) stats.wins.right++; else stats.wins.left++;
  stats.landingSide[rightWon ? 'left' : 'right']++;
  stats.landingX.min = Math.min(stats.landingX.min, ball.x);
  stats.landingX.max = Math.max(stats.landingX.max, ball.x);
  if (ball.x > 412) stats.landingX.beyondPlayerReachRight++;
  const sv = serverIsRight ? 'right' : 'left';
  stats.byServer[sv].serves++;
  if (serverIsRight === rightWon) stats.byServer[sv].serverWins++;
  const keyL = 'L' + b1; const keyR = 'R' + b2;
  stats.boldness[keyL] ??= [0, 0]; stats.boldness[keyL][0]++; if (!rightWon) stats.boldness[keyL][1]++;
  stats.boldness[keyR] ??= [0, 0]; stats.boldness[keyR][0]++; if (rightWon) stats.boldness[keyR][1]++;
  serverIsRight = rightWon; // original rule: the winner serves
}
const out = {
  ...stats,
  leftWinRate: stats.wins.left / (stats.wins.left + stats.wins.right),
  serverWinRate: {
    left: stats.byServer.left.serverWins / stats.byServer.left.serves,
    right: stats.byServer.right.serverWins / stats.byServer.right.serves,
  },
  hyperFrameShare: stats.hyperFrames / stats.frames,
  hyperRallyShare: stats.hyperRallies / rallies,
  meanRallyFrames: stats.frames / rallies,
  landingWrongShare: stats.landingWrong / stats.landingPredictions,
  boldnessWinRate: Object.fromEntries(Object.entries(stats.boldness).sort().map(([k, [n, w]]) => [k, +(w / n).toFixed(4)])),
};
console.log(JSON.stringify(out, null, 1));
