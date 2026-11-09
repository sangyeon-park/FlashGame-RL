"""Fancy Pants: Ruffle parity of the headless engine, shape hit tests and public episode/seed boundaries."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'games/fancypants/assets/FancyPants.swf'
PARITY = ROOT/'measurements/fancypants_parity_20261102'


def node():
    return os.environ.get('FLASHGAME_NODE') or shutil.which('node')


def run_node(script):
    return subprocess.run([node(), '-e', script], cwd=ROOT, check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(node(), 'Requires Node.js')
class ShapeHitTests(unittest.TestCase):
    def test_fill_rules_curves_and_strokes(self):
        # Hand-built geometry in twips, in the layout parseShape produces.
        out = run_node(r"""
const g = require('./games/fancypants/engine/shape.cjs');
const I = { a: 1, b: 0, c: 0, d: 1, tx: 0, ty: 0 };
const square = (x0, y0, s, w) => [[0, x0, y0, 0, 0, x0 + s, y0, w, -1], [0, x0 + s, y0, 0, 0, x0 + s, y0 + s, w, -1],
  [0, x0 + s, y0 + s, 0, 0, x0, y0 + s, w, -1], [0, x0, y0 + s, 0, 0, x0, y0, w, -1]];
const nested = { nonZero: false, layers: [{ edges: [...square(0, 0, 400, 1), ...square(100, 100, 200, 1)] }] };
const nonzero = { nonZero: true, layers: nested.layers };
const curve = { nonZero: false, layers: [{ edges: [[1, 0, 0, 200, -400, 400, 0, 1, -1], [0, 400, 0, 0, 0, 0, 0, 1, -1]] }] };
const line = { nonZero: false, layers: [{ edges: [[0, 0, 0, 0, 0, 1000, 0, 0, 40]] }] };
console.log(JSON.stringify([
  g.shapeHitTest(nested, 50, 50, I), g.shapeHitTest(nested, 200, 200, I), g.shapeHitTest(nonzero, 200, 200, I),
  g.shapeHitTest(nested, 500, 50, I), g.shapeHitTest(curve, 200, -100, I), g.shapeHitTest(curve, 200, -300, I),
  g.shapeHitTest(line, 500, 19, I), g.shapeHitTest(line, 500, 21, I)]));
""")
        self.assertEqual(json.loads(out), [True, False, True, False, True, False, True, False])


class FancyCNNTests(unittest.TestCase):
    def test_cnn_reads_the_terrain_grid_as_layers_rows_columns(self):
        from configs.schema import PPOConfig
        from models.fancypants import VECTOR_FEATURES
        from models.registry import build_model
        model = build_model(PPOConfig(model='fancypants_cnn', hidden_size=64, observation_dim=1127, action_dim=18).to_dict())
        obs = torch.zeros(2, 1127)
        obs[1, VECTOR_FEATURES + 15*21 + 21 + 3] = 1  # walls layer, row 1, column 3
        grid = obs[:, VECTOR_FEATURES:].reshape(-1, 3, 15, 21)
        self.assertEqual(grid.nonzero().tolist(), [[1, 1, 1, 3]])
        self.assertEqual(tuple(model(obs).shape), (2, 18))
        _, _, _, value = model.get_action_and_value(obs)
        self.assertEqual(tuple(value.shape), (2, 1))
        with self.assertRaises(ValueError):
            build_model(PPOConfig(model='fancypants_cnn', observation_dim=1110, action_dim=18).to_dict())


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class FancyParityTests(unittest.TestCase):
    def _replay(self, folder, seed):
        trace = subprocess.run([node(), 'games/fancypants/run_engine.cjs', str(folder/'native.swf'),
                                str(len(json.loads((folder/'masks.json').read_text())) + 2), str(seed), str(folder/'masks.json')],
                               cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
        expected = (folder/'ruffle_trace.txt').read_text(encoding='utf-8').splitlines()
        n = min(len(trace), len(expected))
        self.assertGreater(n, 3000)
        for i in range(n):
            self.assertEqual(trace[i], expected[i], f'first difference at trace line {i}')

    def test_engine_matches_ruffle_web_on_an_environment_episode(self):
        folder = PARITY/'env_random_s10001'
        if not (folder/'ruffle_trace.txt').exists():
            self.skipTest('Requires the saved Ruffle web trace (tools/benchmark/verify_fancypants_ruffle.py)')
        from games.fancypants.ruffle_trace import rng_seed
        report = json.loads((folder/'report.json').read_text())
        self._replay(folder, rng_seed(report['clock_ms']))


@unittest.skipUnless(ASSET.exists() and node(), 'Requires the locally supplied original SWF and Node.js')
class FancyEnvironmentTests(unittest.TestCase):
    def test_seeded_reset_active_mask_and_truncation(self):
        from envs.fancypants.config import FancyConfig
        from envs.fancypants.env import FancyBatch
        env = FancyBatch(FancyConfig(workers=1, max_episode_steps=3), 2, 'cpu', autoreset=True)
        try:
            initial = env.reset(options={'seeds': [10001, 10002]})
            self.assertEqual(tuple(initial.shape), (2, 1127))
            for _ in range(3):
                result = env.step(torch.tensor([5, 0]), active_mask=torch.tensor([True, False]))
                self.assertTrue(torch.equal(result.obs[1], initial[1]))
                self.assertEqual(float(result.rewards[1]), 0)
            self.assertTrue(bool(result.truncated[0]))
            self.assertTrue(torch.isfinite(result.final_obs).all())
            self.assertTrue(torch.equal(env.reset(options={'seeds': [10001, 10002]}), initial))
            with self.assertRaises(ValueError):
                env.step(torch.tensor([18, 0]))
        finally:
            env.close()

    def test_level1_route_distance_follows_the_loop(self):
        # Points along an engine run: start, below the box exit (where the old straight-line shaping
        # stalled), the lower lane into the loop, the platform room past the loop.
        out = run_node(r"""
const c = require('./games/fancypants/env_core.cjs');
const nav = require('./games/fancypants/nav.cjs');
const g = new c.FancyGame({ seed: 10001 });
const f = c.routeField(g.player.root, 'Level1');
console.log(JSON.stringify([[0, 2], [5135, -358], [5450, -545], [6600, -690]].map(([x, y]) => nav.distanceAt(f, x, y))));
""")
        start, stall, lane, room = json.loads(out)
        self.assertTrue(start > stall > lane > room > 0)
        self.assertGreater(stall, 2000)  # the straight line from there to the box is under 1000 px

    def test_level1_route_distance_leads_off_the_unclimbable_ledge(self):
        # The ledge left of the exit room, then the way round: back left, the upper platform, the room.
        out = run_node(r"""
const c = require('./games/fancypants/env_core.cjs');
const nav = require('./games/fancypants/nav.cjs');
const g = new c.FancyGame({ seed: 10001 });
const f = c.routeField(g.player.root, 'Level1');
console.log(JSON.stringify([[7292, -1138], [6900, -1138], [6955, -1271], [7273, -1272], [7536, -1030]].map(([x, y]) => nav.distanceAt(f, x, y))));
""")
        ledge, back, platform, over, door = json.loads(out)
        self.assertTrue(ledge > back > platform > over > door == 0)

    def test_bonus2_route_distance_goes_round_by_the_right_bay(self):
        # Teleport onto Level 1's door and press Up; then the route found in the engine: the tunnel under
        # the pillar, the right bay, the moving block, up onto the lower right platform at its right end,
        # back along it and up the pillar's right face.
        out = run_node(r"""
const c = require('./games/fancypants/env_core.cjs');
const nav = require('./games/fancypants/nav.cjs');
const g = new c.FancyGame({ seed: 10001 });
const ch = g.child('Char'); ch.matrix.tx = 7536 * 20; ch.matrix.ty = (-1030 - 5) * 20;
for (let t = 0; t < 600 && g.area() === 'Level1'; t++) g.frame(t < 30 ? 2 : 0);
const f = c.routeField(g.player.root, 'Bonus2');
console.log(JSON.stringify([g.area(), [[0, -100], [132, 206], [486, 192], [737, 171], [600, -60], [740, -110], [740, -190], [440, -190], [433, -420], [277, -600]]
  .map(([x, y]) => nav.distanceAt(f, x, y))]));
""")
        area, d = json.loads(out)
        self.assertEqual(area, 'Bonus2')
        self.assertEqual(d, sorted(d, reverse=True))
        self.assertEqual(d[-1], 0)

    def test_level2_route_distance_takes_the_springs(self):
        # Teleport through Level 1's and Bonus2's doors; then the route found in the engine: off the
        # unclimbable wall face at x 3,080 to the spring at x 3,673, left along the platform above to the
        # spring at x 2,843 and up.
        out = run_node(r"""
const c = require('./games/fancypants/env_core.cjs');
const nav = require('./games/fancypants/nav.cjs');
const g = new c.FancyGame({ seed: 10001 });
for (const [x, y] of [[7536, -1030], [277, -600]]) {
  const from = g.area(), ch = g.child('Char'); ch.matrix.tx = x * 20; ch.matrix.ty = (y - 5) * 20;
  for (let t = 0; t < 600 && g.area() === from; t++) g.frame(t < 30 ? 2 : 0);
}
const f = c.routeField(g.player.root, 'Level2');
console.log(JSON.stringify([g.area(), [[3093, -2281], [3336, -2151], [3673, -2189], [3739, -2630], [3369, -2588], [3155, -2619], [2958, -3138]]
  .map(([x, y]) => nav.distanceAt(f, x, y))]));
""")
        area, d = json.loads(out)
        self.assertEqual(area, 'Level2')
        self.assertEqual(d, sorted(d, reverse=True))

    def test_approach_reward_is_a_potential_difference_and_stalls_truncate(self):
        out = run_node(r"""
const c = require('./games/fancypants/env_core.cjs');
const g = new c.FancyGame({ seed: 10001 });
const d0 = g.snapshot.dist, hp = g.snapshot.health;
for (let i = 0; i < 300; i++) g.step(12);  // right
// Running into the first enemies costs health; nothing else is rewarded on the way.
const moved = [d0, g.potential, g.snapshot.lives === 3 && g.maxRank === 0,
  g.episodeReturn + 300 * c.REWARD.step + c.REWARD.damage * (hp - g.snapshot.health)];
let r; for (let i = 0; i < 2000 && !g.done; i++) r = g.step(0);
console.log(JSON.stringify([moved, r.truncated, r.terminated, g.stalled, g.sinceProgress, c.STALL_STEPS]));
""")
        (d0, last, clean, approach), truncated, terminated, stalled, since, limit = json.loads(out)
        self.assertTrue(clean)
        self.assertLess(last, d0)
        self.assertAlmostEqual(approach, 0.001*(d0 - last), places=6)
        self.assertEqual([truncated, terminated, stalled, since], [True, False, True, limit])

    def test_explore_mode_rewards_new_cells_and_hides_the_route_field(self):
        out = run_node(r"""
const c = require('./games/fancypants/env_core.cjs');
const g = new c.FancyGame({ seed: 10001, rewardMode: 'explore' });
const route = Array.from(g.observation().slice(25, 42));  // route distance + 16 probes
const hp = g.snapshot.health;
for (let i = 0; i < 300; i++) g.step(12);  // right
const moved = [g.cells.size, g.episodeReturn + 300 * c.REWARD.step + c.REWARD.damage * (hp - g.snapshot.health), g.maxRank];
let r; for (let i = 0; i < 2000 && !g.done; i++) r = g.step(0);
console.log(JSON.stringify([route, moved, r.truncated, g.sinceProgress, c.STALL_STEPS]));
""")
        route, (cells, novelty, rank), truncated, since, limit = json.loads(out)
        self.assertEqual(route, [0]*17)
        self.assertEqual(rank, 0)
        self.assertGreater(cells, 10)
        self.assertAlmostEqual(novelty, 0.01*(cells - 1), places=6)  # the start cell is free
        self.assertEqual([truncated, since], [True, limit])

    def test_route_explore_mode_adds_both_rewards(self):
        out = run_node(r"""
const c = require('./games/fancypants/env_core.cjs');
const g = new c.FancyGame({ seed: 10001, rewardMode: 'route_explore' });
const d0 = g.snapshot.dist, hp = g.snapshot.health, probe = g.observation()[25];
for (let i = 0; i < 300; i++) g.step(12);  // right
console.log(JSON.stringify([probe, g.cells.size, d0 - g.potential,
  g.episodeReturn + 300 * c.REWARD.step + c.REWARD.damage * (hp - g.snapshot.health)]));
""")
        probe, cells, approached, shaped = json.loads(out)
        self.assertGreater(probe, 0)  # the route distance stays in the observation
        self.assertAlmostEqual(shaped, 0.001*approached + 0.01*(cells - 1), places=6)

    def test_route_count_bonus_shrinks_with_repeat_visits(self):
        out = run_node(r"""
const c = require('./games/fancypants/env_core.cjs');
const run = () => { const g = new c.FancyGame({ seed: 10001, rewardMode: 'route_count' });
  const d0 = g.snapshot.dist, hp = g.snapshot.health;
  for (let i = 0; i < 300; i++) g.step(12);
  return [g.cells.size, g.episodeReturn + 300 * c.REWARD.step + c.REWARD.damage * (hp - g.snapshot.health) - 0.001 * (d0 - g.potential)]; };
console.log(JSON.stringify([run(), run(), run(), run()]));
""")
        runs = json.loads(out)
        cells = runs[0][0] - 1  # the start cell is free
        for n, (size, bonus) in enumerate(runs, 1):
            self.assertEqual(size, runs[0][0])  # Level 1 ignores the seed: the same cells every time
            self.assertAlmostEqual(bonus, 0.05*cells/n**0.5, places=6)

    def test_endless_script_halts_and_ends_the_episode(self):
        # ActionJump -5 forever: the engine halts AVM1 (as Ruffle does on its timeout) instead of hanging.
        out = run_node(r"""
const c = require('./games/fancypants/env_core.cjs');
const g = new c.FancyGame({ seed: 10001 });
g.player.queues[0].push({ clip: g.player.root, action: { type: 'normal', code: Buffer.from([0x99, 2, 0, 0xfb, 0xff, 0]) } });
const r = g.step(0);
console.log(JSON.stringify([r.terminated, g.player.halted, g.halted]));
""")
        self.assertEqual(json.loads(out), [True, True, True])

    def test_registered_game_dimensions(self):
        from envs.registry import game_spec
        spec = game_spec('fancypants')
        self.assertEqual((spec.observation_dim, spec.action_dim, spec.gym_id), (1127, 18, 'FlashGameRL/FancyPants-v0'))


if __name__ == '__main__':
    unittest.main()
