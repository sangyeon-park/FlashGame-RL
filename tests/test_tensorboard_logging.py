
from runtime.paths import PROJECT_ROOT, resource_path
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from configs.schema import EnvConfig, PQNConfig, PPOConfig
from training.evaluation import evaluate_random_baseline
from training.trainers.on_policy import train
from training.logging import training_tags, evaluation_tags
from envs.walk_the_stork.env import VectorStorkEnv


class TensorBoardOnlyTests(unittest.TestCase):
    def test_episode_events_keep_individual_values_at_actual_end_steps(self):
        config=replace(PQNConfig(),num_envs=2,num_steps=4,num_minibatches=1,
            hidden_size=8,update_epochs=1,eval_interval=1,seed=1)
        env_config=EnvConfig(.01,-1.,"divide_100","float64",3,20,1)
        def create_env(*args):
            env=VectorStorkEnv(*args)
            reset=env.reset
            def original_start():
                obs=reset()
                env.state[0,0]=81.
                env.distance_pixels[0]=1000.
                return obs
            env.reset=original_start
            return env
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()), \
                mock.patch("envs.walk_the_stork.env.VectorStorkEnv",side_effect=create_env):
            run=Path(temp)/"run"
            status=train(config,env_config,8,run,"calibration","cpu")
            events=EventAccumulator(str(run/"tensorboard"),size_guidance={"scalars":0}).Reload()
            returns=events.Scalars("train/episode_return")
            scores=events.Scalars("train/score")
            self.assertEqual([r.step for r in returns],[2,6,8])
            self.assertEqual([r.step for r in scores],[2,6,8])
            self.assertEqual([r.value for r in scores],[5.,0.,0.])
            self.assertAlmostEqual(returns[0].value,-1.,places=6)
            for r in returns[1:]:
                self.assertAlmostEqual(r.value,.03,places=6)
            self.assertEqual(status["episodes"],len(returns))

    def test_stork_baseline_averages_100_episodes_without_changing_training_rng(self):
        env = EnvConfig(.01, -1., "divide_100", "float64", None, 20, 1)
        before = torch.random.get_rng_state().clone()
        with mock.patch("training.evaluation.evaluate", side_effect=[dict(ep_return=i) for i in range(100)]) as evaluate:
            baseline = evaluate_random_baseline(env)
        self.assertEqual(evaluate.call_count, 100)
        self.assertEqual(baseline["ep_return"], 49.5)
        self.assertEqual(baseline["evaluation_episodes"], 100)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_games_algorithms_and_sigreg_have_only_requested_events(self):
        torch.set_num_threads(1)
        for game in ("walk-the-stork", "struggling"):
            for algorithm in ("pqn", "ppo"):
                for sigreg in (False, True):
                    with self.subTest(game=game, algorithm=algorithm, sigreg=sigreg):
                        base = PQNConfig() if algorithm == "pqn" else PPOConfig()
                        config = replace(base, num_envs=2, num_steps=2, num_minibatches=1,
                            hidden_size=8, update_epochs=1, eval_interval=1, plasticity_interval=1,
                            sigreg_lambda=.1 if sigreg else 0., seed=1)
                        env = EnvConfig(.01, -1., "divide_100", "float64", 2, 20, 2, game=game)
                        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
                            run = Path(temp) / "run"
                            train(config, env, 8, run, "calibration", "cpu")
                            self.assertFalse(list(run.rglob("*.csv")))
                            events = EventAccumulator(str(run / "tensorboard")).Reload()
                            tags = set(events.Tags()["scalars"])
                            allowed = set(training_tags(game, algorithm, sigreg).values())
                            allowed.update(evaluation_tags(game).values())
                            allowed.add("baseline_random_episode_return")
                            self.assertFalse(tags - allowed)
                            self.assertEqual([r.value for r in events.Scalars("train/global_step")], [4., 8.])
                            self.assertEqual([r.value for r in events.Scalars("eval/iteration")], [1., 2.])
                            self.assertEqual(set(events.Tags()["tensors"]),
                                             {"run/config/text_summary", "run/summary/text_summary"})
                            self.assertEqual("train/v_min" in tags, game == "walk-the-stork")
                            self.assertNotIn("eval/distance_m", tags)
                            self.assertIn("eval/score", tags)
                            self.assertEqual([r.step for r in events.Scalars("train/episode_return")], [4,4,8,8])
                            self.assertEqual(len(events.Scalars("train/score")), 4)
                            for event in events.Scalars("train/episode_return"):
                                self.assertAlmostEqual(event.value, .02, places=6)
                            self.assertEqual("train/recent_clear_rate" in tags, game == "struggling")
                            self.assertEqual("train/mean_v" in tags, algorithm == "ppo")
                            self.assertEqual("train/sigreg_loss" in tags, sigreg)
                            checkpoint = torch.load(run / "final.pt", weights_only=False)
                            weights = checkpoint["model_state_dict"]
                            critic = weights["value_head.weight" if algorithm == "ppo" else "final.weight"].norm().item()
                            self.assertAlmostEqual(events.Scalars("plasticity/weight_norm_critic")[-1].value,
                                                   critic, places=5)
                            if algorithm == "ppo":
                                self.assertAlmostEqual(events.Scalars("plasticity/weight_norm_actor")[-1].value,
                                                       weights["final.weight"].norm().item(), places=5)
                            metadata = json.loads((run / "config.json").read_text(encoding="utf-8"))
                            self.assertEqual(metadata["random_baseline"]["evaluation_episodes"], 100)


if __name__ == "__main__":
    unittest.main()
