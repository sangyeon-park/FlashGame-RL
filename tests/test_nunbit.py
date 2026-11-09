"""눈빛보내기 1 (nunbit): Ruffle parity of the kflash engine on saved mouse episodes, game mechanics and environment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'games/nunbit/assets/Nunbit1.swf'
PARITY = ROOT/'measurements/nunbit_parity_20261109b'


def node():
    return os.environ.get('FLASHGAME_NODE') or shutil.which('node')


def run_node(script):
    return subprocess.run([node(), '-e', script], cwd=ROOT, check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class NunbitParityTests(unittest.TestCase):
    def test_engine_matches_ruffle_web_through_each_saved_episode(self):
        folders = sorted(p for p in PARITY.glob('*') if (p/'ruffle_trace.txt').exists())
        if not folders:
            self.skipTest('Requires saved Ruffle web traces (tools/benchmark/verify_kflash_ruffle.py)')
        for folder in folders:
            report = json.loads((folder/'report.json').read_text(encoding='utf-8'))
            expected = (folder/'ruffle_trace.txt').read_text(encoding='utf-8').splitlines()
            trace = subprocess.run([node(), 'games/kflash/run_engine.cjs', str(folder/'trace.swf'), str(report['ticks']),
                                    str(folder/'schedule.json'), '-', str(report['sync_frame']), str(report['clock_ms'])],
                                   cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
            n = report['episode_ticks']
            first = next((i for i, (a, b) in enumerate(zip(trace[:n], expected[:n])) if a != b), None)
            self.assertIsNone(first, f'{folder.name}: first difference at trace line {first}')
            self.assertGreaterEqual(min(len(trace), len(expected)), n)
            # The silent engine never reports onSoundComplete, so the tail after the round may differ (the
            # results screen waits for the time-up jingle); it must still match the saved engine run.
            saved = (folder/'engine_trace.txt').read_text(encoding='utf-8').splitlines()
            self.assertEqual(trace, saved, folder.name)


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class NunbitGameTests(unittest.TestCase):
    def test_bot_beams_boys_and_collects_their_hearts(self):
        out = json.loads(run_node(r"""
const { KFlashEnv } = require('./games/kflash/env_core.cjs');
const g = require('./games/nunbit/game.cjs'), b = require('./games/nunbit/bot.cjs');
const env = new KFlashEnv(g, { seed: 1, maxSteps: 3000 });
let got = 0, popped = 0;
const seen = new Set(), step = env.step.bind(env);
env.step = a => {
  const r = step(a);
  for (const n of g.HEARTS) {
    const c = env.clip(n), f = c ? c.currentFrame : 1;
    if (f >= 5 && f < 113 && !seen.has(n + 'p')) { seen.add(n + 'p'); popped++; }
    if (f >= 113 && !seen.has(n + 'g')) { seen.add(n + 'g'); got++; }
  }
  return r;
};
const r = b.playEpisode(env, {});
console.log(JSON.stringify({ score: r.status.score, success: r.status.success, ret: r.ret, got, popped }));
"""))
        self.assertTrue(out['success'])
        # A boy's frame script names his heart with this._name.split("_") (_root.h_number).
        self.assertGreaterEqual(out['got'], 8)
        self.assertLessEqual(out['popped'], out['got'] + 2)
        self.assertGreater(out['score'], 10000)
        self.assertAlmostEqual(out['ret'], out['score'] / 1000, places=6)

    def test_registered_dimensions_match_the_game_module(self):
        from envs.registry import game_spec
        out = json.loads(run_node("const g=require('./games/nunbit/game.cjs');console.log(JSON.stringify([g.observationDim,g.actionNames.length]))"))
        spec = game_spec('nunbit')
        self.assertEqual([spec.observation_dim, spec.action_dim], out)


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class NunbitEnvironmentTests(unittest.TestCase):
    def test_seeded_reset_active_mask_and_truncation(self):
        from envs.kflash.config import KFlashConfig
        from envs.kflash.env import KFlashBatch
        env = KFlashBatch(KFlashConfig(game='nunbit', workers=1, max_episode_steps=3), 2, 'cpu', autoreset=True)
        try:
            initial = env.reset(options={'seeds': [10001, 10002]})
            self.assertEqual(tuple(initial.shape), (2, 96))
            for _ in range(3):
                result = env.step(torch.tensor([2, 0]), active_mask=torch.tensor([True, False]))
                self.assertTrue(torch.equal(result.obs[1], initial[1]))
            self.assertTrue(bool(result.truncated[0]))
            self.assertTrue(torch.equal(env.reset(options={'seeds': [10001, 10002]}), initial))
            with self.assertRaises(ValueError):
                env.step(torch.tensor([12, 0]))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
