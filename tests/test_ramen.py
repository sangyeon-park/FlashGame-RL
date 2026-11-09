"""슈의 라면가게 (ramen): Ruffle parity of the kflash engine with mouse input, environment contract and reward."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'games/ramen/assets/RamenShop.swf'
PARITY = ROOT/'measurements/ramen_parity_20261109'


def node():
    return os.environ.get('FLASHGAME_NODE') or shutil.which('node')


def run_node(script):
    return subprocess.run([node(), '-e', script], cwd=ROOT, check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class RamenParityTests(unittest.TestCase):
    def test_engine_matches_ruffle_web_on_saved_mouse_episodes(self):
        folders = sorted(p for p in PARITY.glob('*') if (p/'ruffle_trace.txt').exists())
        if not folders:
            self.skipTest('Requires saved Ruffle web traces (tools/benchmark/verify_kflash_ruffle.py)')
        for folder in folders:
            expected = (folder/'ruffle_trace.txt').read_text(encoding='utf-8').splitlines()
            trace = subprocess.run([node(), 'games/kflash/run_engine.cjs', str(folder/'trace.swf'), str(len(expected)),
                                    str(folder/'schedule.json')], cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
            self.assertGreater(len(expected), 1200)
            first = next((i for i, (a, b) in enumerate(zip(trace, expected)) if a != b), None)
            self.assertIsNone(first, f'{folder.name}: first difference at trace line {first}')
            self.assertEqual(len(trace), len(expected))

    def test_tracing_clip_does_not_change_the_game(self):
        # The original SWF (training environment) and the harness SWF (Ruffle comparison) get the same
        # mouse events after the same frames; their game state must agree at the end of every frame.
        out = run_node(r"""
const fs = require('fs');
const { KFlashEnv } = require('./games/kflash/env_core.cjs');
const game = require('./games/ramen/game.cjs');
const bot = require('./games/ramen/bot.cjs');
const { build } = require('./games/kflash/harness.cjs');
const { parseSwf } = require('./games/kflash/engine/swf.cjs');
const { Player } = require('./games/kflash/engine/player.cjs');
const env = new KFlashEnv(game, { logEvents: true, maxSteps: 5000 });
const plan = bot.botPlan(env, { rng: bot.mulberry32(3), jitter: 0.2 });
while (!env.done) env.step(plan.next().value);
const players = [fs.readFileSync(game.swf), build({ original: game.swf, output: null, fields: game.FIELDS })]
  .map(b => new Player(parseSwf(b), { seed: 1, swfBytes: b.length }));
const byFrame = new Map();
for (const [f, type, x, y] of env.events) { if (!byFrame.has(f)) byFrame.set(f, []); byFrame.get(f).push([type, x, y]); }
const snap = p => {
  const get = (...path) => { let o = p.root; for (const k of path) o = o && o.childByName ? o.childByName(k) : null; return o; };
  const parts = [p.root.currentFrame, p.vm.getProp(p.root.obj, 'score_all')];
  for (const pot of game.POTS) { const c = get(pot); parts.push(c ? c.currentFrame : -1, c ? c.matrix.tx : 0);
    for (const q of game.POT_PARTS) { const d = get(pot, 'n', q); parts.push(d ? d.currentFrame : -1); } }
  for (const it of game.ITEMS) { const c = get(it); parts.push(c ? c.currentFrame : -1); }
  return JSON.stringify(parts);
};
let bad = -1;
for (let f = 1; f <= env.frames && bad < 0; f++) {
  for (const p of players) { p.runFrame(); for (const [t, x, y] of byFrame.get(f) || []) p[t === 'move' ? 'mouseMove' : t === 'down' ? 'mouseDown' : 'mouseUp'](x, y); }
  if (snap(players[0]) !== snap(players[1])) bad = f;
}
console.log(JSON.stringify({ frames: env.frames, bad, score: env.last.score, final: snap(players[0]) === snap(players[1]) }));
""")
        r = json.loads(out)
        self.assertGreater(r['frames'], 1200)
        self.assertEqual(r['bad'], -1)
        self.assertTrue(r['final'])


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class RamenGameTests(unittest.TestCase):
    def test_scripted_bot_wins_and_the_shaping_telescopes(self):
        out = run_node(r"""
const { KFlashEnv } = require('./games/kflash/env_core.cjs');
const game = require('./games/ramen/game.cjs');
const bot = require('./games/ramen/bot.cjs');
const env = new KFlashEnv(game, { maxSteps: 5000 });
const start = env.last.ingredients;
const r = bot.playEpisode(env);
console.log(JSON.stringify({ ret: r.ret, score: r.status.score, success: r.status.success, root: env.root().currentFrame,
  steps: r.actions.length, frames: env.frames, start, end: env.last.ingredients, dim: env.observation().length }));
""")
        r = json.loads(out)
        self.assertEqual((r['score'], r['success'], r['root']), (21000, True, 116))
        self.assertEqual(r['dim'], 86)
        # return = score/1000 + 2 (won) + 0.1 x (ingredients at the end - at the start)
        self.assertAlmostEqual(r['ret'], 21 + 2 + 0.1*(r['end'] - r['start']), places=6)

    def test_drop_checks_accept_every_ingredient_at_the_pot_points(self):
        out = run_node(r"""
const { KFlashEnv } = require('./games/kflash/env_core.cjs');
const game = require('./games/ramen/game.cjs');
const parts = ['water', 'lamyunCut', 'sup_in', 'egg_in', 'pa_in'];
const fails = [];
for (let p = 0; p < 4; p++) for (let i = 0; i < 5; i++) {
  const env = new KFlashEnv(game, {});
  env.step(1 + i); env.step(6 + p);
  if (!(env.clip(game.POTS[p], 'n', parts[i]).currentFrame > 1)) fails.push([game.POTS[p], parts[i]]);
}
console.log(JSON.stringify(fails));
""")
        self.assertEqual(json.loads(out), [])

    def test_registered_dimensions_match_the_game_module(self):
        from envs.registry import game_spec
        from games.kflash.runtime import GAMES
        out = json.loads(run_node("const g=require('./games/ramen/game.cjs');console.log(JSON.stringify([g.observationDim,g.actionNames.length]))"))
        spec = game_spec('ramen')
        self.assertEqual([spec.observation_dim, spec.action_dim], out)
        self.assertEqual([GAMES['ramen']['observation_dim'], GAMES['ramen']['actions']], out)


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class RamenEnvironmentTests(unittest.TestCase):
    def test_seeded_reset_active_mask_and_truncation(self):
        from envs.kflash.config import KFlashConfig
        from envs.kflash.env import KFlashBatch
        env = KFlashBatch(KFlashConfig(game='ramen', workers=1, max_episode_steps=3), 2, 'cpu', autoreset=True)
        try:
            initial = env.reset(options={'seeds': [10001, 10002]})
            self.assertEqual(tuple(initial.shape), (2, 86))
            for _ in range(3):
                result = env.step(torch.tensor([1, 0]), active_mask=torch.tensor([True, False]))
                self.assertTrue(torch.equal(result.obs[1], initial[1]))
                self.assertEqual(float(result.rewards[1]), 0)
            self.assertTrue(bool(result.truncated[0]))
            self.assertTrue(torch.isfinite(result.final_obs).all())
            self.assertTrue(torch.equal(env.reset(options={'seeds': [10001, 10002]}), initial))
            with self.assertRaises(ValueError):
                env.step(torch.tensor([14, 0]))
            self.assertEqual(env.events(0)['seed'], 10001)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
