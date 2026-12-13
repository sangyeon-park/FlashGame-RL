"""줌마의 고기굽기 (gogi, SWF4): Ruffle parity on saved mouse-drag episodes, SWF4 semantics, game mechanics and environment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'games/gogi/assets/Gogi.swf'
PARITY = ROOT/'measurements/gogi_parity_20261109'


def node():
    return os.environ.get('FLASHGAME_NODE') or shutil.which('node')


def run_node(script):
    return subprocess.run([node(), '-e', script], cwd=ROOT, check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class GogiParityTests(unittest.TestCase):
    def test_engine_matches_ruffle_web_on_saved_episodes(self):
        folders = sorted(p for p in PARITY.glob('*') if (p/'ruffle_trace.txt').exists())
        if not folders:
            self.skipTest('Requires saved Ruffle web traces (tools/benchmark/verify_kflash_ruffle.py)')
        for folder in folders:
            report = json.loads((folder/'report.json').read_text(encoding='utf-8'))
            expected = (folder/'ruffle_trace.txt').read_text(encoding='utf-8').splitlines()
            trace = subprocess.run([node(), 'games/kflash/run_engine.cjs', str(folder/'trace.swf'), str(report['ticks']),
                                    str(folder/'schedule.json'), '-', str(report['sync_frame']), str(report['clock_ms'])],
                                   cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
            # Whole trace, including the frames after the game ends.
            first = next((i for i, (a, b) in enumerate(zip(trace, expected)) if a != b), None)
            self.assertIsNone(first, f'{folder.name}: first difference at trace line {first}')
            self.assertEqual(len(trace), len(expected), folder.name)


@unittest.skipUnless(node(), 'Requires Node.js')
class Swf4SemanticsTests(unittest.TestCase):
    """value.rs / activation.rs SWF4 rules, on a hand-assembled SWF4 movie."""

    def test_swf4_conversions_and_paths(self):
        out = json.loads(run_node(r"""
const W = require('./games/kflash/engine/swf_write.cjs');
const { parseSwf } = require('./games/kflash/engine/swf.cjs');
const { Player } = require('./games/kflash/engine/player.cjs');
const a = new W.Asm();
a.push('t').push('1').push('1').op(0x0e).setVar();          // Equals (SWF4): boolean true
a.push('s').push('').push('/:t').getVar().op(0x21).setVar();  // StringAdd: "1"
a.push('d').push('1').push('0').op(0x0d).setVar();           // Divide by zero: "#ERROR#"
a.push('x').push('abc').push('1').op(0x0a).setVar();         // Add: non-numeric string is 0
a.push('r').push('_root').getVar().setVar();                 // no _root before SWF5
a.push('dot').push('a.b').getVar().setVar();                 // '.' is not a separator before SWF5
a.op(0x07);
const header = Buffer.from([0x00, 0x00, 0x0c, 0x01, 0x00]);   // empty rect (0-bit fields), 12 fps, 1 frame
const swf = { version: 4, header, tags: [{ code: 12, body: a.build() }, { code: 1, body: Buffer.alloc(0) }, { code: 0, body: Buffer.alloc(0) }] };
const bytes = W.writeSwf(swf, false);
const p = new Player(parseSwf(bytes), { seed: 1, swfBytes: bytes.length });
p.runFrame();
const v = n => p.vm.getProp(p.root.obj, n);
console.log(JSON.stringify({ s: v('s'), d: v('d'), x: v('x'), r: v('r') === undefined, dot: v('dot') === undefined }));
"""))
        self.assertEqual(out, {'s': '1', 'd': '#ERROR#', 'x': 1, 'r': True, 'dot': True})


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class GogiGameTests(unittest.TestCase):
    def test_bot_clears_and_raw_meat_costs_items(self):
        out = json.loads(run_node(r"""
const { KFlashEnv } = require('./games/kflash/env_core.cjs');
const g = require('./games/gogi/game.cjs'), b = require('./games/gogi/bot.cjs');
const env = new KFlashEnv(g, { seed: 1, maxSteps: 5000 });
let serves = 0, rounds = 0, prev = env.last.score, prevRound = env.last.round;
const step = env.step.bind(env);
env.step = a => { const res = step(a); if (env.last.score > prev) serves++; if (env.last.round !== prevRound && !env.last.ended) rounds++;
  prev = env.last.score; prevRound = env.last.round; return res; };
const r = b.playEpisode(env, {});
const raw = new KFlashEnv(g, { seed: 2, maxSteps: 5000 });
let lost = 0;
for (let s = 0; s < 3; s++) { const res = raw.step(1 + g.SLOTS + s); lost += res.reward; }
const layouts = [1, 2].map(seed => { const e = new KFlashEnv(g, { seed }); const p = g.piece(e, 0); return [p.x, p.y]; });
console.log(JSON.stringify({ bot: r.status, ret: r.ret, serves, rounds, cook: g.COOK, serve: g.SERVE, item: g.ITEM, roundBonus: g.ROUND, rawItems: raw.last.items, rawScore: raw.last.score, lost, layouts }));
"""))
        bot = out['bot']
        self.assertTrue(bot['ended'] and bot['success'])
        self.assertGreaterEqual(bot['score'], 5000)
        self.assertEqual(bot['items'], 5)
        # Reward v3: points/500 + 1 per good serve + 2 per new set of ten + 5 for the clear + the cooking potential left.
        self.assertGreater(out['serves'], 0)
        self.assertGreater(out['rounds'], 0)
        self.assertAlmostEqual(out['ret'], bot['score'] / 500 + out['serve'] * out['serves'] + out['roundBonus'] * out['rounds'] + 5
                               + out['cook'] * bot['cooked'], places=4)
        # Serving raw meat: no points, one item per piece, the combo reset.
        self.assertEqual((out['rawItems'], out['rawScore']), (2, 0))
        self.assertAlmostEqual(out['lost'], -3 * out['item'], places=6)
        self.assertNotEqual(out['layouts'][0], out['layouts'][1])

    def test_registered_dimensions_match_the_game_module(self):
        from envs.registry import game_spec
        out = json.loads(run_node("const g=require('./games/gogi/game.cjs');console.log(JSON.stringify([g.observationDim,g.actionNames.length]))"))
        spec = game_spec('gogi')
        self.assertEqual([spec.observation_dim, spec.action_dim], out)


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class GogiEnvironmentTests(unittest.TestCase):
    def test_seeded_reset_active_mask_and_truncation(self):
        from envs.kflash.config import KFlashConfig
        from envs.kflash.env import KFlashBatch
        env = KFlashBatch(KFlashConfig(game='gogi', workers=1, max_episode_steps=3), 2, 'cpu', autoreset=True)
        try:
            initial = env.reset(options={'seeds': [10001, 10002]})
            self.assertEqual(tuple(initial.shape), (2, 169))
            for _ in range(3):
                result = env.step(torch.tensor([1, 0]), active_mask=torch.tensor([True, False]))
                self.assertTrue(torch.equal(result.obs[1], initial[1]))
            self.assertTrue(bool(result.truncated[0]))
            self.assertTrue(torch.equal(env.reset(options={'seeds': [10001, 10002]}), initial))
            with self.assertRaises(ValueError):
                env.step(torch.tensor([21, 0]))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
