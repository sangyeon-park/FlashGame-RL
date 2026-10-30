
from runtime.paths import PROJECT_ROOT, resource_path
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from configs.schema import EnvConfig, PQNConfig
import training.trainers.on_policy as train_pqn


class ResumeTests(unittest.TestCase):
    def test_json_recovers_from_temporary_windows_reader_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)/"status.json"
            target.write_text('{"old": true}', encoding="utf-8")
            original = Path.replace
            attempts = []

            def replace(path, destination):
                attempts.append(path)
                if len(attempts) < 3:
                    raise PermissionError("reader temporarily omitted delete sharing")
                return original(path, destination)

            with mock.patch.object(Path, "replace", replace), mock.patch.object(train_pqn.time, "sleep"):
                train_pqn.write_json(target, {"new": True})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"new": True})
            self.assertEqual(len(attempts), 3)

    def test_interrupted_training_restores_optimizer_and_appends_steps(self):
        torch.set_num_threads(1)
        config = PQNConfig(num_envs=2, num_steps=4, num_minibatches=2, hidden_size=16,
                           update_epochs=2, eval_interval=1, seed=1)
        env = EnvConfig(.01, -1., "divide_100", "float64", None, None, 2, game="struggling")
        original = train_pqn.log_scalars

        def fail_once(writer, row, tags, step):
            original(writer, row, tags, step)
            if "train/iteration" in tags.values() and step == 8:
                raise RuntimeError("deliberate interruption after a completed optimizer update")

        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(temp)/"run"
            with mock.patch.object(train_pqn, "log_scalars", fail_once), self.assertRaises(RuntimeError):
                train_pqn.train(config, env, 24, output, "training", "cpu")
            before = torch.load(output/"interrupted.pt", weights_only=False)
            self.assertEqual(before["global_step"], 8)
            self.assertEqual(float(next(iter(before["optimizer_state_dict"]["state"].values()))["step"]), 4.)
            result = train_pqn.train(config, env, 24, output, "training", "cpu", resume=output/"interrupted.pt")
            after = torch.load(output/"final.pt", weights_only=False)
            self.assertEqual(result["state"], "completed")
            self.assertEqual(after["global_step"], 24)
            self.assertEqual(float(next(iter(after["optimizer_state_dict"]["state"].values()))["step"]), 12.)
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events = EventAccumulator(str(output/"tensorboard")).Reload()
            self.assertEqual(sorted(r.step for r in events.Scalars("train/global_step")), [8, 16, 24])
            self.assertFalse(list(output.glob("*.csv")))
            self.assertEqual(after["training_state"]["global_step"], 24)
            history = json.loads((output/"config.json").read_text(encoding="utf-8"))["resume_history"]
            self.assertEqual(history[0]["global_step"], 8)

    def _config(self, **changes):
        return (PQNConfig(num_envs=2, num_steps=4, num_minibatches=2, hidden_size=16,
                          update_epochs=2, eval_interval=1, seed=1, **changes),
                EnvConfig(.01, -1., "divide_100", "float64", None, None, 2, game="struggling"))

    def test_mid_rollout_interrupt_saves_last_update_boundary(self):
        torch.set_num_threads(1)
        config, env = self._config()
        from algorithms.pqn import PQNAgent
        original, calls = PQNAgent.act, []

        def fail_mid_rollout(agent, *args):
            calls.append(1)
            if len(calls) == 6:
                raise KeyboardInterrupt
            return original(agent, *args)

        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(temp)/"run"
            with mock.patch.object(PQNAgent, "act", fail_mid_rollout), self.assertRaises(KeyboardInterrupt):
                train_pqn.train(config, env, 24, output, "training", "cpu")
            before = torch.load(output/"interrupted.pt", weights_only=False)
            # Two of four second-rollout steps ran; the model is still the first update's.
            self.assertEqual((before["global_step"], before["iteration"]), (8, 1))
            self.assertEqual(before["training_state"]["global_step"], 8)
            self.assertEqual(float(next(iter(before["optimizer_state_dict"]["state"].values()))["step"]), 4.)
            result = train_pqn.train(config, env, 24, output, "training", "cpu", resume=output/"interrupted.pt")
            self.assertEqual((result["state"], result["global_step"]), ("completed", 24))

    def test_interrupt_inside_update_is_not_resumable(self):
        torch.set_num_threads(1)
        config, env = self._config()
        from algorithms.pqn import PQNAgent
        original, calls = PQNAgent.learn, []

        def fail_second_update(agent, returns):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return original(agent, returns)

        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(temp)/"run"
            with mock.patch.object(PQNAgent, "learn", fail_second_update), self.assertRaises(KeyboardInterrupt):
                train_pqn.train(config, env, 24, output, "training", "cpu")
            self.assertIs(torch.load(output/"interrupted.pt", weights_only=False)["training_state"]["resumable"], False)
            with self.assertRaisesRegex(ValueError, "optimizer update"):
                train_pqn.train(config, env, 24, output, "training", "cpu", resume=output/"interrupted.pt")

    def test_fixed_rollout_learning_rate_schedule_is_unchanged(self):
        torch.set_num_threads(1)
        config, env = self._config(anneal_lr=True)
        from algorithms.pqn import PQNAgent
        rates = []
        original = PQNAgent.set_learning_rate

        def record(agent, value):
            rates.append(value)
            original(agent, value)

        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(PQNAgent, "set_learning_rate", record):
            train_pqn.train(config, env, 24, Path(temp)/"run", "training", "cpu")
        self.assertEqual(rates, [config.learning_rate*(1-i/3) for i in range(3)])


if __name__ == "__main__":
    unittest.main()
