import tempfile
from pathlib import Path
import unittest
from training.fast_checkpoint import fast_finish_time, save_fast_checkpoint
import torch
from experiments.qwop.html.after_training import capture_checkpoint


class FastCheckpointTests(unittest.TestCase):
    def metrics(self, seconds=60.):
        return dict(clear_rate=1., terminated=True, truncated=False,
                    finish_time_seconds=seconds, ep_return=100.)

    def test_only_clean_complete_finite_evaluations(self):
        for changes in (dict(clear_rate=0.), dict(clear_rate=.5), dict(terminated=False),
                        dict(truncated=True), dict(finish_time_seconds=None),
                        dict(finish_time_seconds=float('nan')), dict(finish_time_seconds=-1),
                        dict(episodes=[dict(success=False)])):
            with self.subTest(changes=changes):
                self.assertIsNone(fast_finish_time(self.metrics() | changes))

    def test_speed_independent_of_return_and_ties_keep_old(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            def save(value):
                return lambda path: path.write_text(value)
            self.assertTrue(save_fast_checkpoint(output, self.metrics(70), 1, save('first')))
            self.assertTrue(save_fast_checkpoint(output, self.metrics(60) | dict(ep_return=1), 2, save('fast')))
            self.assertFalse(save_fast_checkpoint(output, self.metrics(60), 3, save('tie')))
            self.assertFalse(save_fast_checkpoint(output, self.metrics(80) | dict(ep_return=9000), 4, save('slow')))
            self.assertEqual((output / 'best_fast.pt').read_text(), 'fast')

    def test_failed_write_preserves_previous(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            save_fast_checkpoint(output, self.metrics(70), 1, lambda p: p.write_text('old'))
            def fail(path):
                raise RuntimeError('save failed')
            with self.assertRaises(RuntimeError):
                save_fast_checkpoint(output, self.metrics(60), 2, fail)
            self.assertEqual((output / 'best_fast.pt').read_text(), 'old')

    def test_running_checkpoint_capture_preserves_bytes_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / 'latest.pt'
            torch.save(dict(env_config=dict(game='qwop'), global_step=123,
                            eval=self.metrics(), model_state_dict={'w': torch.tensor([1.])}), source)
            capture_checkpoint(output, 'latest.pt')
            self.assertEqual(source.read_bytes(), (output / 'best_fast.pt').read_bytes())
            source.write_bytes(b'partial checkpoint')
            capture_checkpoint(output, 'latest.pt')
            self.assertEqual(torch.load(output/'best_fast.pt', weights_only=False)['global_step'], 123)
