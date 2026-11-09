"""죽림고수 (jukrim): Ruffle parity on saved keyboard episodes (AS2 classes, imported assets, timers, page clock),
game mechanics and environment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'games/jukrim/assets/Jukrim.swf'
RES = ROOT/'games/jukrim/assets/original/hangame/gosu_RES.swf'
PARITY = ROOT/'measurements/jukrim_parity_20261109'


def node():
    return os.environ.get('FLASHGAME_NODE') or shutil.which('node')


def run_node(script):
    return subprocess.run([node(), '-e', script], cwd=ROOT, check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(ASSET.exists() and RES.exists() and node(), 'Requires the locally supplied original SWFs and Node.js')
class JukrimParityTests(unittest.TestCase):
    def test_engine_matches_ruffle_web_on_saved_keyboard_episodes(self):
        folders = sorted(p for p in PARITY.glob('*') if (p/'ruffle_trace.txt').exists())
        if not folders:
            self.skipTest('Requires saved Ruffle web traces (tools/benchmark/verify_kflash_ruffle.py)')
        for folder in folders:
            report = json.loads((folder/'report.json').read_text(encoding='utf-8'))
            imports = {url: str(ROOT/'games'/rel) for url, rel in
                       {'http://images.hangame.co.kr/static/flash/flashgame/game/lang/gosu_RES.swf': 'jukrim/assets/original/hangame/gosu_RES.swf'}.items()}
            (folder/'imports.json').write_text(json.dumps(imports), encoding='utf-8')
            expected = (folder/'ruffle_trace.txt').read_text(encoding='utf-8').splitlines()
            trace = subprocess.run([node(), 'games/kflash/run_engine.cjs', str(folder/'trace.swf'), str(report['ticks']), str(folder/'schedule.json'),
                                    '-', '0', str(report['clock_ms']), str(report['launch_ticks']), str(folder/'imports.json'), report['date_mode']],
                                   cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
            first = next((i for i, (a, b) in enumerate(zip(trace, expected)) if a != b), None)
            n = report['episode_ticks']
            self.assertTrue(first is None or first >= n, f'{folder.name}: first difference at trace line {first}')
            self.assertGreaterEqual(min(len(trace), len(expected)), n)


@unittest.skipUnless(ASSET.exists() and RES.exists() and node(), 'Requires the locally supplied original SWFs and Node.js')
class JukrimGameTests(unittest.TestCase):
    def test_bot_dodges_and_the_game_record_follows_the_clock(self):
        out = json.loads(run_node(r"""
const { KFlashEnv } = require('./games/kflash/env_core.cjs');
const g = require('./games/jukrim/game.cjs'), b = require('./games/jukrim/bot.cjs');
const env = new KFlashEnv(g, { seed: 1, maxSteps: 20000 });
const r = b.playEpisode(env, {});
const still = new KFlashEnv(g, { seed: 1, maxSteps: 20000 });
let n = 0; while (!still.done) { still.step(0); n++; }
console.log(JSON.stringify({ bot: r.status, botFrames: env.playFrames, still: still.last, stillFrames: still.playFrames, ret: r.ret }));
"""))
        # Standing still is hit within two seconds; the scripted dodger lasts longer.
        self.assertLess(out['stillFrames'], 90)
        self.assertGreater(out['botFrames'], 3 * out['stillFrames'])
        for side, frames in (('bot', out['botFrames']), ('still', out['stillFrames'])):
            status = out[side]
            self.assertTrue(status['ended'])
            # The game's own record (1/100 s, a speed-hack-checked SecurityNumberLight; it starts a little
            # after play does) keeps pace with the frames played, which needs `new Date()` and getTimer()
            # to advance together: with a pinned date every update would be rejected and it stays 0.
            self.assertLessEqual(status['record'] / 100, frames / 30)
            self.assertGreaterEqual(status['record'] / 100, frames / 30 - 1.5)
        self.assertAlmostEqual(out['ret'], out['bot']['score'] - 1, places=6)

    def test_registered_dimensions_match_the_game_module(self):
        from envs.registry import game_spec
        out = json.loads(run_node("const g=require('./games/jukrim/game.cjs');console.log(JSON.stringify([g.observationDim,g.actionNames.length]))"))
        spec = game_spec('jukrim')
        self.assertEqual([spec.observation_dim, spec.action_dim], out)


@unittest.skipUnless(ASSET.exists() and RES.exists() and node(), 'Requires the locally supplied original SWFs and Node.js')
class JukrimEnvironmentTests(unittest.TestCase):
    def test_seeded_reset_active_mask_and_truncation(self):
        from envs.kflash.config import KFlashConfig
        from envs.kflash.env import KFlashBatch
        env = KFlashBatch(KFlashConfig(game='jukrim', workers=1, max_episode_steps=3), 2, 'cpu', autoreset=True)
        try:
            initial = env.reset(options={'seeds': [10001, 10002]})
            self.assertEqual(tuple(initial.shape), (2, 80))
            for _ in range(3):
                result = env.step(torch.tensor([3, 0]), active_mask=torch.tensor([True, False]))
                self.assertTrue(torch.equal(result.obs[1], initial[1]))
            self.assertTrue(bool(result.truncated[0]))
            self.assertTrue(torch.equal(env.reset(options={'seeds': [10001, 10002]}), initial))
            with self.assertRaises(ValueError):
                env.step(torch.tensor([9, 0]))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
