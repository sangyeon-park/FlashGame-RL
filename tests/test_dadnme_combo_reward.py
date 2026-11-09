import math
import unittest
from games.dadnme.combo_reward import ComboRewardConfig, ComboVarietyReward


class ComboVarietyTests(unittest.TestCase):
    def setUp(self):
        self.tracker = ComboVarietyReward(('ground_a', 'ground_s', 'dash_air', 'juggle'))

    def hit(self, seq, family, checkpoint=0, **kwargs):
        return self.tracker.credit(checkpoint=checkpoint, event_id=seq,
                                   family=family, damage=kwargs.pop('damage', 10), **kwargs)

    def test_two_strong_combos_cannot_collect_other_families_budgets(self):
        reward = sum(self.hit(i, ('dash_air', 'juggle')[i % 2]) for i in range(1000))
        self.assertAlmostEqual(reward, 3 * 2 / 4)
        self.assertEqual(self.tracker.counts['ground_a'], 0)

    def test_unused_family_beats_frequent_one(self):
        repeated = [self.hit(i, 'dash_air') for i in range(4)]
        self.assertEqual(repeated, [0.375, 0.1875, 0.09375, 0.046875])
        self.assertEqual(self.hit(4, 'ground_a'), 0.375)
        self.assertLessEqual(sum(repeated), 3 / 4)

    def test_whiff_unfinished_and_unattributed_damage_do_not_count(self):
        for kwargs in ({'damage': 0}, {'completed': False}, {'player_attributed': False}):
            self.assertEqual(self.hit(0, 'ground_a', **kwargs), 0)
        self.assertEqual(self.tracker.counts['ground_a'], 0)

    def test_multitarget_and_relabelled_duplicate_are_not_extra_combos(self):
        self.hit(0, 'ground_a')
        self.assertEqual(self.hit(1, 'ground_s'), 0.375)
        self.assertEqual(self.hit(1, 'juggle'), 0)
        self.assertEqual(self.hit(0, 'juggle', checkpoint=9), 0)
        self.assertEqual(self.tracker.checkpoint, 0)

    def test_progress_does_not_replenish_and_backtracking_is_ignored(self):
        self.assertEqual(self.hit(0, 'ground_a', checkpoint=2), 0.375)
        self.assertEqual(self.hit(1, 'ground_a', checkpoint=3), 0.1875)
        before = self.tracker.state()
        self.assertEqual(self.hit(2, 'juggle', checkpoint=1), 0)
        self.assertEqual(self.tracker.state(), before)

    def test_total_bonus_is_exactly_a_bounded_coverage_score(self):
        total = 0
        for seq in range(80):
            family = self.tracker.families[(seq * 7 + seq // 3) % 4]
            total += self.hit(seq, family)
            expected = 3 / 4 * sum(1 - 0.5 ** n for n in self.tracker.counts.values())
            self.assertAlmostEqual(total, expected)
            self.assertLessEqual(total, 3)

    def test_balanced_use_beats_same_number_of_narrow_uses(self):
        narrow = sum(self.hit(i, 'dash_air') for i in range(12))
        self.tracker.reset()
        balanced = sum(self.hit(i, self.tracker.families[i % 4]) for i in range(12))
        self.assertGreater(balanced, narrow)
        self.assertAlmostEqual(balanced, 3 * (1 - 0.5 ** 3))

    def test_observation_retains_counts_and_resets_with_episode(self):
        initial = self.tracker.observation()
        self.assertEqual(len(initial), 2 * 4 + 3)
        self.assertEqual(initial[-1], 1)
        self.hit(0, 'ground_a'); self.hit(1, 'ground_s')
        early = self.tracker.observation()
        self.hit(2, 'ground_a'); self.hit(3, 'ground_s')
        later = self.tracker.observation()
        self.assertEqual(early[4:8], later[4:8])
        self.assertNotEqual(early[:4], later[:4])
        self.assertTrue(all(math.isfinite(v) and 0 <= v <= 1 for v in later))
        self.tracker.reset()
        self.assertEqual(self.tracker.observation(), initial)

    def test_degenerate_decay_and_zero_budget(self):
        tracker = ComboVarietyReward(('a', 'b'), ComboRewardConfig(repeat_decay=0))
        for seq, expected in enumerate((1.5, 0, 0)):
            self.assertEqual(tracker.credit(checkpoint=0, event_id=seq, family='a', damage=1), expected)
        tracker = ComboVarietyReward(('a',), ComboRewardConfig(episode_budget=0))
        self.assertEqual(tracker.credit(checkpoint=0, event_id=0, family='a', damage=1), 0)
        self.assertEqual(tracker.observation()[-1], 0)

    def test_invalid_settings_and_unknown_families(self):
        for kwargs in ({'repeat_decay': 1}, {'repeat_decay': -1}, {'episode_budget': math.nan}):
            with self.assertRaises(ValueError):
                ComboRewardConfig(**kwargs)
        with self.assertRaises(ValueError):
            self.hit(0, 'unregistered_animation')


if __name__ == '__main__':
    unittest.main()
