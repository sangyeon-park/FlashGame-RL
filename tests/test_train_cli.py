"""Validate optimizer CLI wiring without launching a training run."""

from runtime.paths import PROJECT_ROOT, resource_path

import contextlib
import io
import unittest
from pathlib import Path
from unittest import mock

import training.trainers.on_policy as train_pqn


class TrainCLITests(unittest.TestCase):
    def test_default_outputs_are_grouped_by_game_and_algorithm(self):
        for game in ("struggling", "walk-the-stork"):
            for algorithm in ("pqn", "ppo"):
                with self.subTest(game=game, algorithm=algorithm):
                    path = train_pqn.resolve_output(None, game, algorithm)
                    self.assertEqual(path.parent, train_pqn.ROOT / "runs" / game)
                    self.assertTrue(path.name.startswith(algorithm + "_"))

    def test_legacy_managed_output_removes_redundant_game_prefix(self):
        for game in ("struggling", "walk-the-stork"):
            path = train_pqn.ROOT / "runs" / f"{game}_pqn_example"
            self.assertEqual(train_pqn.resolve_output(path, game, "pqn"),
                             path.parent / game / "pqn_example")
        path = train_pqn.ROOT / "runs" / "pqn_example"
        self.assertEqual(train_pqn.resolve_output(path, "walk-the-stork", "pqn"),
                         path.parent / "walk-the-stork" / path.name)

    def test_resume_without_output_reuses_checkpoint_directory(self):
        checkpoint = Path("custom_run") / "final.pt"
        self.assertEqual(train_pqn.resolve_output(None, "struggling", "pqn", checkpoint),
                         checkpoint.parent)

    def test_struggling_game_and_default_game_are_forwarded(self):
        for game in ("struggling", "walk-the-stork"):
            argv = ["train_pqn", "--total-timesteps", "4096", "--output", "unused_mock_output",
                    "--device", "cpu", "--game", game]
            summary = dict(global_step=4096, elapsed_seconds=1,
                           best_eval=dict(safe_frames=1), final_eval=dict(safe_frames=1))
            with mock.patch("sys.argv", argv), mock.patch.object(train_pqn, "train", return_value=summary) as train, \
                 contextlib.redirect_stdout(io.StringIO()):
                train_pqn.main()
            env_config = train.call_args.args[1]
            self.assertEqual(env_config.game, game)
            self.assertEqual(env_config.eval_episodes, 16 if game == "struggling" else 1)
            self.assertEqual(env_config.alive_reward, .01)
            self.assertEqual(env_config.death_reward, -1.)

    def invoke(self, arguments):
        summary = dict(global_step=4096, elapsed_seconds=1,
                       best_eval=dict(safe_frames=1), final_eval=dict(safe_frames=1))
        argv = ["train_pqn", "--total-timesteps", "4096", "--output",
                "unused_mock_output", "--device", "cpu", *arguments]
        with mock.patch("sys.argv", argv), \
             mock.patch.object(train_pqn, "train", return_value=summary) as train, \
             contextlib.redirect_stdout(io.StringIO()):
            train_pqn.main()
        train.assert_called_once()
        self.assertEqual(train.call_args.args[3], Path("unused_mock_output"))
        return train.call_args.args[0]

    def test_default_is_adamw_with_zero_decay(self):
        config = self.invoke([])
        self.assertEqual(config.optimizer, "adamw")
        self.assertEqual(config.weight_decay, 0.)

    def test_progress_options_are_console_only(self):
        argv = ['train_pqn', '--total-timesteps', '4096', '--progress-interval', '5', '--no-progress']
        summary = dict(global_step=4096, elapsed_seconds=1, best_eval=None, final_eval=dict(safe_frames=1))
        with mock.patch('sys.argv', argv), mock.patch.object(train_pqn, 'train', return_value=summary) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            train_pqn.main()
        self.assertEqual(run.call_args.kwargs['progress_interval'], 5.)
        self.assertFalse(run.call_args.kwargs['show_progress'])
        for interval in ('0', 'nan', '-1'):
            with mock.patch('sys.argv', ['train_pqn', '--total-timesteps', '4096', '--progress-interval', interval]), \
                 mock.patch.object(train_pqn, 'train') as run, contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit):
                train_pqn.main()
            run.assert_not_called()

    def test_ppo_selects_pqn_model_defaults_and_supports_overrides(self):
        config = self.invoke(["--algorithm", "ppo"])
        self.assertEqual(config.algorithm, "ppo")
        self.assertEqual(config.optimizer, "adamw")
        self.assertEqual(config.adam_eps, 1e-8)
        self.assertEqual(config.max_grad_norm, 10.)
        self.assertFalse(config.anneal_lr)
        self.assertFalse(config.layer_norm)
        self.assertEqual(config.network_architecture, "shared")
        self.assertEqual((config.num_envs, config.num_steps, config.num_minibatches,
                          config.update_epochs, config.hidden_size), (4, 128, 4, 4, 256))
        config = self.invoke(["--algorithm", "ppo", "--num-envs", "16",
            "--gae-lambda", ".9", "--anneal-lr", "--layer-norm", "--optimizer", "adam", "--weight-decay", ".01"])
        self.assertEqual(config.num_envs, 16)
        self.assertEqual(config.gae_lambda, .9)
        self.assertTrue(config.anneal_lr)
        self.assertTrue(config.layer_norm)
        self.assertEqual(config.optimizer, "adam")

    def test_adamw_kron_and_legacy_adam_accept_decay(self):
        for optimizer in ("adamw", "kron", "adam"):
            for flag in ("--weight-decay", "--weight_decay"):
                with self.subTest(optimizer=optimizer, flag=flag):
                    config = self.invoke(["--optimizer", optimizer, flag, ".02"])
                    self.assertEqual(config.optimizer, optimizer)
                    self.assertEqual(config.weight_decay, .02)

    def test_invalid_decay_rejected_before_training(self):
        for value in ("-1", "nan", "inf"):
            with self.subTest(value=value), mock.patch("sys.argv", ["train_pqn",
                    "--total-timesteps", "4096", "--output", "unused_mock_output",
                    "--weight-decay", value]), mock.patch.object(train_pqn, "train") as train, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train_pqn.main()
            train.assert_not_called()

    def test_algorithm_specific_options_are_not_silently_ignored(self):
        for options in (["--algorithm", "ppo", "--final-epsilon", ".001"],
                        ["--algorithm", "pqn", "--gae-lambda", ".9"]):
            with self.subTest(options=options), mock.patch("sys.argv", ["train_pqn",
                    "--total-timesteps", "4096", "--output", "unused_mock_output", *options]), \
                    mock.patch.object(train_pqn, "train") as train, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train_pqn.main()
            train.assert_not_called()

    def test_qwop_workers_pass_to_environment_and_reject_other_backends(self):
        summary=dict(global_step=4096,elapsed_seconds=1,best_eval=None,final_eval={'safe_frames':1})
        with mock.patch('sys.argv',['train_pqn','--game','qwop','--total-timesteps','4096',
                '--output','unused_mock_output','--qwop-workers','4','--gamma','1']), \
                mock.patch.object(train_pqn,'train',return_value=summary) as train, \
                contextlib.redirect_stdout(io.StringIO()):
            train_pqn.main()
        self.assertEqual(train.call_args.args[1].qwop_workers,4)
        for options in (['--game','qwop','--qwop-backend','embedded','--qwop-workers','4'],
                        ['--qwop-workers','4'],['--game','qwop','--qwop-workers','0']):
            with mock.patch('sys.argv',['train_pqn','--total-timesteps','4096',*options]), \
                    mock.patch.object(train_pqn,'train') as train, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train_pqn.main()
            train.assert_not_called()

    def test_qwop_process_mode_passes_to_trainer_and_rejects_incompatible_game(self):
        summary=dict(global_step=4096,elapsed_seconds=1,best_eval=None,final_eval={'safe_frames':1})
        with mock.patch('sys.argv',['train_pqn','--game','qwop','--total-timesteps','4096',
                '--output','unused_mock_output','--qwop-workers','2','--qwop-worker-mode','process','--gamma','1']), \
                mock.patch.object(train_pqn,'train',return_value=summary) as train, \
                contextlib.redirect_stdout(io.StringIO()):
            train_pqn.main()
        self.assertEqual(train.call_args.args[1].qwop_worker_mode,'process')
        for options in (['--qwop-worker-mode','process'],
                        ['--game','qwop','--qwop-backend','embedded','--qwop-worker-mode','process']):
            with mock.patch('sys.argv',['train_pqn','--total-timesteps','4096',*options]), \
                    mock.patch.object(train_pqn,'train') as train, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train_pqn.main()
            train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
