"""Convert legacy CSV runs once, then remove only their training CSV files."""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from configs.schema import EnvConfig
from training.logging import training_tags, evaluation_tags, prepare_training_row, log_scalars
from training.evaluation import evaluate_random_baseline
from training.trainers.on_policy import ROOT
from training.checkpoints import write_json


def migrate(apply=False):
    results = (resource_path('RL/results')).resolve()
    workspace = ROOT.parent.resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = workspace / "measurements" / f"tensorboard_archive_{stamp}"
    report = []
    for metadata_path in sorted(results.glob("*/*/config.json")):
        run = metadata_path.parent
        csv_paths = [run / f"{name}.csv" for name in ("training", "evaluation", "episodes")]
        if not any(path.exists() for path in csv_paths):
            continue
        for path in csv_paths:
            if not path.resolve().is_relative_to(results):
                raise ValueError(f"CSV outside results: {path}")
        print(f"{'Converting' if apply else 'Would convert'} {run}", flush=True)
        if not apply:
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        game = metadata.get("game", metadata.get("env_config", {}).get("game", "walk-the-stork"))
        algorithm = metadata.get("algorithm", "pqn")
        config = EnvConfig(**dict(metadata["env_config"], game=game))
        baseline = evaluate_random_baseline(config, 100)
        metadata["random_baseline"] = baseline
        train_tags = training_tags(game, algorithm, metadata["config"].get("sigreg_lambda", 0) > 0)
        eval_tags = evaluation_tags(game)
        metadata["logging"] = dict(format="tensorboard", schema_version=2, baseline_episodes=100,
                                   training_tags=train_tags, evaluation_tags=eval_tags)
        staged = run / f"tensorboard_staged_{stamp}"
        with SummaryWriter(str(staged), max_queue=1000, flush_secs=120) as writer:
            for part, tags in (("training", train_tags), ("evaluation", eval_tags)):
                path = run / f"{part}.csv"
                if not path.exists():
                    continue
                with path.open(encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        if row.get("global_step") is None:
                            continue
                        if part == "training":
                            row = prepare_training_row(row, algorithm)
                        log_scalars(writer, row, tags, int(row["global_step"]))
            writer.add_scalar("baseline_random_episode_return", baseline["ep_return"], 0)
            writer.add_text("run/config", json.dumps(metadata, indent=2), 0)
            summary = run / "startup_summary.txt"
            writer.add_text("run/summary", summary.read_text(encoding="utf-8") if summary.exists()
                            else f"{game} {algorithm}: migrated historical run", 0)
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        events = EventAccumulator(str(staged)).Reload()
        allowed = set(train_tags.values()) | set(eval_tags.values()) | {"baseline_random_episode_return"}
        if not set(events.Tags()["scalars"]) <= allowed:
            raise AssertionError("Unexpected TensorBoard tag")
        old = run / "tensorboard"
        backup = archive / run.relative_to(results) / "tensorboard"
        if not backup.resolve().is_relative_to(workspace) or not old.resolve().is_relative_to(results):
            raise ValueError("Archive paths must remain in this workspace")
        if old.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            old.rename(backup)
        staged.rename(old)
        write_json(metadata_path, metadata)
        # Preserve exact recent completion accounting for legacy checkpoint resumes
        # before removing the episode table.
        state_path = run / "status.json"
        if state_path.exists() and csv_paths[2].exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            with csv_paths[2].open(encoding="utf-8", newline="") as stream:
                episodes = list(csv.DictReader(stream))
            state["recent_clears"] = [r.get("cleared") == "True" for r in episodes[-50:]]
            state["training_finish_entries"] = sum(r.get("cleared") == "True" for r in episodes)
            write_json(state_path, state)
        removed = []
        for path in csv_paths:
            if path.exists():
                removed.append(dict(path=str(path), bytes=path.stat().st_size))
                path.unlink()
        report.append(dict(run=str(run), archived_events=str(backup), removed_csv=removed,
                           baseline_episodes=100, scalar_tags=events.Tags()["scalars"]))
    if apply:
        write_json(workspace / "measurements" / "tensorboard_only_migration_20261004.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    migrate(parser.parse_args().apply)
