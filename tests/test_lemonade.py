"""레모네이드 팔기 (lemonade, SWF4 story): Ruffle parity on saved episodes, the "next" button task and the environment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'games/lemonade/assets/Lemonade.swf'
PARITY = ROOT/'measurements/lemonade_parity_20261109'


def node():
    return os.environ.get('FLASHGAME_NODE') or shutil.which('node')


def run_node(script):
    return subprocess.run([node(), '-e', script], cwd=ROOT, check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class LemonadeParityTests(unittest.TestCase):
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
            first = next((i for i, (a, b) in enumerate(zip(trace, expected)) if a != b), None)
            self.assertIsNone(first, f'{folder.name}: first difference at trace line {first}')
            self.assertEqual(len(trace), len(expected), folder.name)


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class LemonadeGameTests(unittest.TestCase):
    def test_bot_finishes_and_early_last_press_restarts(self):
        out = json.loads(run_node(r"""
const { KFlashEnv } = require('./games/kflash/env_core.cjs');
const g = require('./games/lemonade/game.cjs'), b = require('./games/lemonade/bot.cjs');
const env = new KFlashEnv(g, { seed: 1, maxSteps: 600 });
const r = b.playEpisode(env, {});
// Spam "next": the last scene's button is pressable while that scene still plays and sends the story to frame 1.
const spam = new KFlashEnv(g, { seed: 1, maxSteps: 600 });
let lowest = 0, ret = 0, peak = 0;
while (!spam.done) { const s = spam.step(1); ret += s.reward; peak = Math.max(peak, spam.last.score); lowest = Math.min(lowest, s.reward); }
// Waiting only: the title screen never moves.
const idle = new KFlashEnv(g, { seed: 1, maxSteps: 20 });
while (!idle.done) idle.step(0);
console.log(JSON.stringify({ bot: r.status, ret: r.ret, steps: r.actions.length, spam: spam.last, spamRet: ret, peak, lowest,
  idle: idle.last, idleFrame: idle.root().currentFrame }));
"""))
        self.assertTrue(out['bot']['ended'] and out['bot']['success'])
        self.assertEqual(out['bot']['score'], 14)
        self.assertAlmostEqual(out['ret'], 14, places=6)
        self.assertEqual(out['peak'], 13)
        self.assertEqual(out['lowest'], -13)
        self.assertFalse(out['spam']['ended'])
        self.assertAlmostEqual(out['spamRet'], out['spam']['score'], places=6)
        self.assertEqual((out['idle']['score'], out['idleFrame']), (0, 6))

    def test_registered_dimensions_match_the_game_module(self):
        from envs.registry import game_spec
        out = json.loads(run_node("const g=require('./games/lemonade/game.cjs');console.log(JSON.stringify([g.observationDim,g.actionNames.length]))"))
        spec = game_spec('lemonade')
        self.assertEqual([spec.observation_dim, spec.action_dim], out)


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class LemonadeEnvironmentTests(unittest.TestCase):
    def test_seeded_reset_active_mask_and_truncation(self):
        from envs.kflash.config import KFlashConfig
        from envs.kflash.env import KFlashBatch
        env = KFlashBatch(KFlashConfig(game='lemonade', workers=1, max_episode_steps=3), 2, 'cpu', autoreset=True)
        try:
            initial = env.reset(options={'seeds': [10001, 10002]})
            self.assertEqual(tuple(initial.shape), (2, 23))
            for _ in range(3):
                result = env.step(torch.tensor([1, 0]), active_mask=torch.tensor([True, False]))
                self.assertTrue(torch.equal(result.obs[1], initial[1]))
            self.assertTrue(bool(result.truncated[0]))
            self.assertTrue(torch.equal(env.reset(options={'seeds': [10001, 10002]}), initial))
            with self.assertRaises(ValueError):
                env.step(torch.tensor([2, 0]))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
