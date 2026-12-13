"""QWOP html/flash are versions of one game: lookup, legacy IDs and the --version option."""
import unittest


class GameVersionTests(unittest.TestCase):
    def test_versions_resolve_to_registered_ids(self):
        from envs.registry import game_spec, game_versions, task_package
        self.assertEqual(game_versions('qwop'), ('html', 'flash'))
        self.assertEqual(game_spec('qwop').id, 'qwop')
        self.assertEqual(game_spec('qwop', 'html').id, 'qwop')
        self.assertEqual(game_spec('qwop', 'flash').id, 'qwop/flash')
        self.assertEqual(game_spec('qwop/flash').version, 'flash')
        self.assertEqual(game_spec('qwop/html').id, 'qwop')
        self.assertEqual(game_spec('FlashGameRL/QWOP-v0').id, 'qwop')
        self.assertEqual(game_spec('qwop-flash').id, 'qwop/flash')  # former game ID
        self.assertEqual(task_package('qwop'), 'envs.qwop.html')
        self.assertEqual(task_package('qwop', 'flash'), 'envs.qwop.flash')
        self.assertEqual(task_package('walk-the-stork'), 'envs.walk_the_stork')
        for game, version in (('qwop', 'swf'), ('clop', 'flash'), ('qwop/flash', 'html'), ('qwop/html', 'flash')):
            with self.assertRaises(ValueError):
                game_spec(game, version)

    def test_flash_config_and_legacy_checkpoint_values(self):
        from envs.registry import resolve_config
        config = resolve_config('qwop', version='flash')
        self.assertEqual(config.game, 'qwop/flash')
        legacy = dict(config.to_dict(), game='qwop-flash')
        self.assertEqual(resolve_config(legacy['game'], legacy).game, 'qwop/flash')

    def test_version_option_folds_into_game(self):
        from training.train import merge_version_argument
        cases = [
            (['x', '--game', 'qwop', '--version', 'flash', '--seed', '1'], ['x', '--game', 'qwop/flash', '--seed', '1']),
            (['x', '--version=flash', '--game=qwop'], ['x', '--game=qwop/flash']),
            (['x', '--game', 'qwop', '--version', 'html'], ['x', '--game', 'qwop']),
            (['x', '--game', 'clop'], ['x', '--game', 'clop']),
        ]
        for argv, expected in cases:
            merge_version_argument(argv)
            self.assertEqual(argv, expected)


if __name__ == '__main__':
    unittest.main()
