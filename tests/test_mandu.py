"""고향만두 (mandu): Ruffle parity of the kflash engine (incl. static-text hit tests), judgement and environment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'games/mandu/assets/GohyangMandu.swf'
PARITY = ROOT/'measurements/mandu_parity_20261109'


def node():
    return os.environ.get('FLASHGAME_NODE') or shutil.which('node')


def run_node(script):
    return subprocess.run([node(), '-e', script], cwd=ROOT, check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class ManduParityTests(unittest.TestCase):
    def test_engine_matches_ruffle_web_on_saved_mouse_episodes(self):
        folders = sorted(p for p in PARITY.glob('*') if (p/'ruffle_trace.txt').exists())
        if not folders:
            self.skipTest('Requires saved Ruffle web traces (tools/benchmark/verify_kflash_ruffle.py)')
        for folder in folders:
            expected = (folder/'ruffle_trace.txt').read_text(encoding='utf-8').splitlines()
            trace = subprocess.run([node(), 'games/kflash/run_engine.cjs', str(folder/'trace.swf'), str(len(expected)),
                                    str(folder/'schedule.json')], cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
            first = next((i for i, (a, b) in enumerate(zip(trace, expected)) if a != b), None)
            self.assertIsNone(first, f'{folder.name}: first difference at trace line {first}')
            self.assertEqual(len(trace), len(expected))


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class ManduGameTests(unittest.TestCase):
    def test_judgement_of_shapes_cooking_and_dough(self):
        out = run_node(r"""
const { KFlashEnv } = require('./games/kflash/env_core.cjs');
const g = require('./games/mandu/game.cjs'), b = require('./games/mandu/bot.cjs');
const rows = [];
for (const shape of ['long', 'ttoari', 'squash']) for (const cook of ['boil', 'bake', 'steam']) {
  const env = new KFlashEnv(g, { maxSteps: 200 });
  const r = b.playEpisode(env, { shape, cook });
  rows.push([shape, cook, r.status.success, Math.round(r.ret * 3)]);
}
const env = new KFlashEnv(g, { maxSteps: 200 });
const r = b.playEpisode(env, { water: b.A.bottom_6 });
rows.push(['water3', 'bake', r.status.success, Math.round(r.ret * 3), g.marks(env)]);
console.log(JSON.stringify(rows));
""")
        rows = {(r[0], r[1]): r[2:] for r in json.loads(out)}
        # The game's frame-175 rules: long + bake, ttoari + boil/steam, squash + boil.
        right = {('long', 'bake'), ('ttoari', 'boil'), ('ttoari', 'steam'), ('squash', 'boil')}
        for key, value in rows.items():
            if key[0] == 'water3':
                self.assertEqual(value, [False, 2, [True, True, False]])
            elif key in right:
                self.assertEqual(value, [True, 6], key)    # return 2 = three parts + success
            else:
                self.assertEqual(value, [False, 2], key)   # filling and dough right, pair wrong

    def test_registered_dimensions_match_the_game_module(self):
        from envs.registry import game_spec
        out = json.loads(run_node("const g=require('./games/mandu/game.cjs');console.log(JSON.stringify([g.observationDim,g.actionNames.length]))"))
        spec = game_spec('mandu')
        self.assertEqual([spec.observation_dim, spec.action_dim], out)


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class ManduEnvironmentTests(unittest.TestCase):
    def test_seeded_reset_active_mask_and_truncation(self):
        from envs.kflash.config import KFlashConfig
        from envs.kflash.env import KFlashBatch
        env = KFlashBatch(KFlashConfig(game='mandu', workers=1, max_episode_steps=3), 2, 'cpu', autoreset=True)
        try:
            initial = env.reset(options={'seeds': [10001, 10002]})
            self.assertEqual(tuple(initial.shape), (2, 59))
            for _ in range(3):
                result = env.step(torch.tensor([1, 0]), active_mask=torch.tensor([True, False]))
                self.assertTrue(torch.equal(result.obs[1], initial[1]))
            self.assertTrue(bool(result.truncated[0]))
            self.assertTrue(torch.equal(env.reset(options={'seeds': [10001, 10002]}), initial))
            with self.assertRaises(ValueError):
                env.step(torch.tensor([17, 0]))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
