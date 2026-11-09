"""Dad n Me backend equivalence and public episode/seed boundaries."""
from dataclasses import replace
import os
from pathlib import Path
import shutil
import unittest

import numpy as np
import torch

from envs.dadnme.config import DadConfig
from envs.dadnme.env import DadBatch


ASSET=Path(__file__).resolve().parents[1]/'games/dadnme/assets/DadNMe.swf'


@unittest.skipUnless(ASSET.exists() and (os.environ.get('FLASHGAME_NODE') or shutil.which('node')),
                     'Requires locally supplied original SWF and Node.js')
class DadBackendTests(unittest.TestCase):
    def test_combo_mode_masks_and_autoreset_keep_history_isolated(self):
        for mode in ('combo_v2', 'combo_v3', 'combo_v4', 'combo_v5'):
            with self.subTest(mode=mode):
                self._combo_mode_isolation(mode)

    def _combo_mode_isolation(self, mode):
        from games.dadnme.combo_reward import FEATURES
        c = DadConfig(backend='native', workers=1, max_episode_steps=3, reward_mode=mode)
        env = DadBatch(c, 2, 'cpu', autoreset=True)
        try:
            initial = env.reset(options={'seeds': [10002, 10003]})
            self.assertEqual(initial.shape, (2, 256 + FEATURES[mode]))
            for i in range(3):
                result = env.step(torch.tensor([14, 3]), active_mask=torch.tensor([True, False]))
                self.assertTrue(torch.equal(result.obs[1], initial[1]))
                self.assertEqual(float(result.rewards[1]), 0)
            self.assertTrue(bool(result.truncated[0]))
            self.assertEqual(float(result.obs[0, 256:265].sum()), 0)
            self.assertTrue(torch.isfinite(result.final_obs).all())
            env.reset(options={'seeds': [10002, 10003]})
            self.assertTrue(torch.equal(env.reset(options={'seeds': [10002, 10003]}), initial))
        finally:
            env.close()

    def test_combo_best_replay_preserves_physics_and_base_reward(self):
        import json
        from games.dadnme.native_runtime import NativeDadRunner
        source = ASSET.parents[3]/'measurements/dadnme_best_ten_20261101/actions.json'
        if not source.exists():
            self.skipTest('Requires saved successful PPO replay')
        actions = json.loads(source.read_text())
        for mode in ('combo_v2', 'combo_v3', 'combo_v4', 'combo_v5'):
            base = NativeDadRunner(1, autoreset=False)
            combo = NativeDadRunner(1, autoreset=False, reward_mode=mode)
            try:
                base.reset([10002]); combo.reset([10002]); previous_bonus = 0
                for action in actions:
                    _, a, x = base.step([action]); _, b, y = combo.step([action])
                    np.testing.assert_array_equal(a, b[:, :256])
                    bonus = float(y[0, 12])
                    np.testing.assert_allclose(x[0, 0] + bonus - previous_bonus, y[0, 0], atol=2e-6, rtol=1e-5)
                    previous_bonus = bonus
                self.assertEqual(float(y[0, 7]), 1)
                self.assertEqual(float(y[0, 9]), 38)
                self.assertGreater(previous_bonus, 0)
                if mode == 'combo_v2':
                    self.assertLessEqual(previous_bonus, 3*2/9+1e-6)
                elif mode == 'combo_v3':
                    # Never more than the scaled attributed damage.
                    self.assertLessEqual(previous_bonus, DadConfig().combo_scale*float(y[0, -1])+1e-6)
                elif mode == 'combo_v5':
                    # Each qualifying chain (>= min_damage hp) earns at most the full rotation bonus.
                    c = DadConfig()
                    self.assertLessEqual(previous_bonus, c.combo_rotation_bonus*float(y[0, -1])/c.combo_min_damage+1e-6)
                else:
                    # At most cap families per checkpoint section at the full section bonus.
                    c = DadConfig()
                    self.assertLessEqual(previous_bonus, 11*c.combo_section_cap*c.combo_section_bonus+1e-6)
                print(f'{mode}: bonus={previous_bonus:.4f} damage={float(y[0, -1]):.0f} counts={y[0, 16:-1].astype(int).tolist()}')
            finally:
                base.close(); combo.close()

    def test_combo_v5_options_change_only_bonus_and_clear_reward(self):
        import json
        from games.dadnme.native_runtime import NativeDadRunner
        source = ASSET.parents[3]/'measurements/dadnme_best_ten_20261101/actions.json'
        if not source.exists():
            self.skipTest('Requires saved successful PPO replay')
        plain = NativeDadRunner(1, autoreset=False, reward_mode='combo_v5')
        tuned = NativeDadRunner(1, autoreset=False, reward_mode='combo_v5', combo_length_weight=0.5, combo_clear_bonus=30.0,
                                combo_boss_scale=0.0)
        hurt = NativeDadRunner(1, autoreset=False, reward_mode='combo_v5', combo_length_weight=0.5, combo_clear_bonus=30.0,
                               combo_boss_scale=0.0, combo_boss_hurt=5.0, combo_prefix_bonus=1.0)
        try:
            plain.reset([10002]); tuned.reset([10002]); hurt.reset([10002]); extra = penalty = 0.0
            for action in json.loads(source.read_text()):
                a, _, x = plain.step([action]); b, _, y = tuned.step([action]); c, _, z = hurt.step([action])
                np.testing.assert_array_equal(a[:, :256], b[:, :256]); np.testing.assert_array_equal(a[:, :256], c[:, :256])
                extra += float(y[0, 0] - x[0, 0])
                # The boss-phase hurt penalty only ever lowers the reward (at most 5 per health bar).
                self.assertLessEqual(float(z[0, 0]), float(y[0, 0]) + 1e-6); penalty += float(y[0, 0] - z[0, 0])
            self.assertLessEqual(penalty, 5.0 + 1e-4)
            self.assertEqual(float(y[0, 7]), 1)
            # Longer patterns earn at least as much; the clear adds exactly the extra bonus.
            # (The boss fight earns no bonus with boss_scale 0, so the tuned bonus can be lower.)
            np.testing.assert_allclose(extra, float(y[0, 12] - x[0, 12]) + 30.0, atol=1e-3)
            print(f'combo_v5 length weight 0.5, boss 0: bonus {float(x[0, 12]):.4f} -> {float(y[0, 12]):.4f}; boss hurt penalty {penalty:.4f}')
        finally:
            plain.close(); tuned.close(); hurt.close()

    def test_combo_v5_stage_switch_matches_direct_options(self):
        import json
        from dataclasses import replace
        from envs.dadnme.config import DadConfig
        from envs.dadnme.env import DadBatch
        from games.dadnme.native_runtime import NativeDadRunner
        source = ASSET.parents[3]/'measurements/dadnme_best_ten_20261101/actions.json'
        if not source.exists():
            self.skipTest('Requires saved successful PPO replay')
        options = dict(combo_length_weight=0.5, combo_prefix_bonus=1.0, combo_prefix_ladder=True)
        staged = NativeDadRunner(1, autoreset=False, reward_mode='combo_v5', combo_clear_bonus=30.0)
        direct = NativeDadRunner(1, autoreset=False, reward_mode='combo_v5', combo_clear_bonus=30.0, **options)
        try:
            staged.configure_v5(**options)
            # The new options take effect at the next reset, so the staged episode is the direct one.
            a0, b0 = staged.reset([10002]), direct.reset([10002]); np.testing.assert_array_equal(a0, b0)
            for action in json.loads(source.read_text()):
                a, _, x = staged.step([action]); b, _, y = direct.step([action])
                np.testing.assert_array_equal(a, b); np.testing.assert_array_equal(x, y)
        finally:
            staged.close(); direct.close()
        config = DadConfig(workers=1, reward_mode='combo_v5', combo_stage=dict(step=100, **options))
        config.validate()
        for bad in (dict(step=0, combo_length_weight=0.5), dict(step=100), dict(step=100, horse_enemy=True),
                    dict(step=100, combo_length_weight=-1.0)):
            with self.assertRaises(ValueError):
                replace(config, combo_stage=bad).validate()
        with self.assertRaises(ValueError):
            replace(config, reward_mode='combo_v4').validate()
        env = DadBatch(config, 2, 'cpu')
        try:
            env.on_global_step(99); self.assertIsNone(env.combo_stage_applied_at)
            self.assertEqual(env.workers[0].v5['combo_length_weight'], 0.0)
            env.on_global_step(128); env.on_global_step(256)
            self.assertEqual(env.combo_stage_applied_at, 128)
            self.assertEqual({k: env.workers[0].v5[k] for k in options}, options)
            self.assertEqual(env.training_metadata()['combo_stage_applied_at'], 128)
        finally:
            env.close()

    def test_horse_enemy_changes_only_observation_and_horse_reward(self):
        import json
        from games.dadnme.native_runtime import NativeDadRunner
        source = ASSET.parents[3]/'measurements/dadnme_best_ten_20261101/actions.json'
        if not source.exists():
            self.skipTest('Requires saved successful PPO replay')
        base = NativeDadRunner(1, autoreset=False)
        horse = NativeDadRunner(1, autoreset=False, horse_enemy=True)
        try:
            base.reset([10002]); horse.reset([10002]); extra = 0.0; shown = 0
            for action in json.loads(source.read_text()):
                _, a, x = base.step([action]); _, b, y = horse.step([action])
                # Same game: every statistic except the reward and the return matches.
                np.testing.assert_array_equal(np.delete(x, [0, 4], 1), np.delete(y, [0, 4], 1))
                extra += float(y[0, 0] - x[0, 0])
                # Outside the enemy slots (and the alive-enemy count) the observation is unchanged.
                same = np.r_[0:7, 8:76, 238:256]
                np.testing.assert_array_equal(a[:, same], b[:, same])
                shown += int(not np.array_equal(a, b))
            self.assertEqual(float(y[0, 7]), 1)
            self.assertEqual(float(y[0, 9]), 38)
            self.assertGreater(shown, 0)
            np.testing.assert_allclose(extra, 3*0.005*20, atol=1e-4)  # three punches on the horse
        finally:
            base.close(); horse.close()

    def test_seed_restarts_and_autoreset_match_reference_across_workers(self):
        torch.set_num_threads(1)
        config=DadConfig(backend='cpu',workers=2,max_episode_steps=7)
        js=DadBatch(config,3,'cpu',seed=5)
        cpp=DadBatch(replace(config,backend='native'),3,'cpu',seed=5)
        try:
            for seed in (5,99,5):
                a=js.reset(seed=seed);b=cpp.reset(seed=seed)
                np.testing.assert_array_equal(a.numpy().view('u4'),b.numpy().view('u4'))
                initial=a.clone()
                for t in range(16):
                    actions=torch.tensor([(t*7+i)%36 for i in range(3)])
                    mask=torch.tensor([True,t%3!=0,True])
                    x=js.step(actions,active_mask=mask);y=cpp.step(actions,active_mask=mask)
                    for field in ('obs','final_obs','rewards','terminated','truncated','episode_returns'):
                        self.assertTrue(torch.equal(getattr(x,field),getattr(y,field)),field)
                for i in range(3):self.assertEqual(js.masks(i),cpp.masks(i))
                # An explicit reset must rewind episode RNG, including after autoresets.
                self.assertTrue(torch.equal(initial,cpp.reset(seed=seed)))
        finally:js.close();cpp.close()


if __name__=='__main__':unittest.main()
