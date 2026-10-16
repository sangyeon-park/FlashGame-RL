"""Console reporting works without a TTY and does not change learning."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from dataclasses import replace

import torch
from configs.schema import PQNConfig, PPOConfig
from envs.registry import resolve_config
from training.progress import TrainingProgress, evaluation_summary, format_progress
from training.trainers.on_policy import train


class TrainingProgressTests(unittest.TestCase):
    def test_live_panel_replaces_previous_rows_and_evaluation_phase(self):
        class Terminal(io.StringIO):
            def __init__(self):
                super().__init__()
                self.rows = ['']
                self.cursor = 0

            def write(self, text):
                super().write(text)
                if text.startswith('\033['):
                    self.cursor -= int(text[2:text.index('F')])
                    self.rows[self.cursor:] = ['']
                else:
                    for char in text:
                        if char == '\n':
                            self.cursor += 1
                            self.rows.append('')
                        else:
                            self.rows[self.cursor] += char
                return len(text)

        stream = Terminal()
        reporter = TrainingProgress('unused', stream=stream, live=True)
        initial = dict(algorithm='pqn', global_step=0, total_timesteps=1000)
        with mock.patch('training.progress.shutil.get_terminal_size', return_value=os.terminal_size((80, 24))):
            reporter.publish(initial)
            reporter.phase('evaluating', global_step=100)
            self.assertIn('evaluating', '\n'.join(stream.rows))
            reporter.publish(dict(initial, global_step=200, elapsed_seconds=10,
                observed_clean_episodes=2, episodes=50, best_eval=dict(ep_return=10)), force=True)
            visible = '\n'.join(stream.rows)
            self.assertNotIn('evaluating', visible)
            self.assertNotIn('| 0/1,000', visible)
            self.assertEqual(visible.count('[PQN running]'), 1)
            self.assertIn('20.0%', visible)
            self.assertIn('2/50', visible)
            self.assertIn('Best checkpoint:', visible)
            # A smaller panel must also erase stale rows from a larger one.
            reporter.publish(initial, force=True)
            self.assertNotIn('Best checkpoint:', '\n'.join(stream.rows))
            self.assertNotIn('2/50', '\n'.join(stream.rows))

    def test_non_tty_throttle_and_forced_evaluation(self):
        stream = io.StringIO()
        clock = [0.]
        reporter = TrainingProgress('unused', stream=stream, clock=lambda: clock[0])
        status = dict(algorithm='pqn', global_step=100, total_timesteps=1000, elapsed_seconds=10)
        reporter.publish(status)
        first = stream.getvalue()
        self.assertNotIn('\033[', first)
        self.assertIn('10.0%', first)
        self.assertIn('ETA=00:01:30', first)
        self.assertIn('Latest eval: pending', first)
        clock[0] = 1.
        reporter.publish(status)
        self.assertEqual(first, stream.getvalue())
        reporter.publish(status, new_best=True)
        self.assertIn('New best checkpoint:', stream.getvalue())
        reporter = TrainingProgress('unused', enabled=False, stream=stream)
        before = stream.getvalue()
        reporter.publish(status, force=True)
        self.assertEqual(before, stream.getvalue())

    def test_qwop_quality_and_terminal_reason_are_visible(self):
        text = evaluation_summary(dict(global_step=4096, ep_return=1400,
            distance_m=60, mean_step_reward=.19, clear_rate=0, frames=7500,
            episodes=[dict(termination_reason='task_timeout')]))
        for value in ('step=4,096', 'return=1400.00', 'distance=60.00m',
                      'reward/frame=0.1900', 'clean=0.0%', 'end=task_timeout'):
            self.assertIn(value, text)
        self.assertIn('ETA=-', format_progress(dict(global_step=0, total_timesteps=100)))
        for interval in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                TrainingProgress('unused', interval)

    def test_reporting_does_not_change_model_or_evaluation(self):
        torch.set_num_threads(1)
        env = resolve_config('walk-the-stork', max_episode_steps=4, eval_max_steps=4)
        for base in (PQNConfig(), PPOConfig()):
            config = replace(base, seed=1, num_envs=2, num_steps=2,
                             num_minibatches=1, update_epochs=1, hidden_size=8, eval_interval=1)
            with self.subTest(algorithm=config.algorithm), tempfile.TemporaryDirectory() as temp:
                checkpoints = []
                for enabled in (False, True):
                    output = Path(temp) / str(enabled)
                    stdout = io.StringIO()
                    with contextlib.redirect_stdout(stdout):
                        result = train(config, env, 8, output, 'training', 'cpu',
                                       baseline_episodes=2, show_progress=enabled)
                    self.assertEqual(result['latest_eval']['global_step'], 8)
                    saved = json.loads((output/'status.json').read_text(encoding='utf8'))
                    self.assertEqual(saved['latest_eval'], result['latest_eval'])
                    if enabled:
                        self.assertIn('100.0%', stdout.getvalue())
                        self.assertIn('Latest eval:', stdout.getvalue())
                        self.assertIn('Best model:', stdout.getvalue())
                    checkpoints.append(torch.load(output/'final.pt', weights_only=False))
                for key, tensor in checkpoints[0]['model_state_dict'].items():
                    self.assertTrue(torch.equal(tensor, checkpoints[1]['model_state_dict'][key]), key)
                for key in ('ep_return', 'frames', 'score'):
                    self.assertEqual(checkpoints[0]['eval'][key], checkpoints[1]['eval'][key])


if __name__ == '__main__':
    unittest.main()
