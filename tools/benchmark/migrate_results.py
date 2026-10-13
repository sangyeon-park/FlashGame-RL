"""Move legacy result directories into per-game folders without changing run data."""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import hashlib
import json
from pathlib import Path

ROOT = PROJECT_ROOT
RESULTS = resource_path('RL/RL') / "results"
GAMES = ("walk-the-stork", "struggling")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_moves():
    plans = []
    for source in sorted(RESULTS.iterdir()):
        if not source.is_dir() or source.name in GAMES:
            continue
        config_path = source / "config.json"
        if not config_path.is_file():
            raise ValueError(f"Cannot identify the game for {source}")
        metadata = json.loads(config_path.read_text(encoding="utf-8-sig"))
        game = metadata.get("game", metadata.get("env_config", {}).get("game", "walk-the-stork"))
        if game not in GAMES:
            raise ValueError(f"Unknown game in {config_path}: {game}")
        target = RESULTS / game / source.name.removeprefix(game + "_")
        if not source.resolve().is_relative_to(RESULTS.resolve()) or not target.resolve().is_relative_to(RESULTS.resolve()):
            raise ValueError("Migration paths must remain inside RL/results")
        if target.exists():
            raise FileExistsError(target)
        plans.append((source, target))
    return plans


def migrate(apply=False):
    plans = plan_moves()
    replacements, preserved = [], []
    for source, target in plans:
        for old, new in ((str(source), str(target)), (source.as_posix(), target.as_posix()),
                         (str(source.relative_to(ROOT)), str(target.relative_to(ROOT))),
                         (source.relative_to(ROOT).as_posix(), target.relative_to(ROOT).as_posix())):
            replacements.extend(((old, new), (old.replace("\\", "\\\\"), new.replace("\\", "\\\\"))))
        print(f"{source} -> {target}", flush=True)
        if apply:
            for path in source.rglob("*"):
                if path.is_file() and (path.suffix in (".pt", ".csv") or "tfevents" in path.name):
                    preserved.append((target / path.relative_to(source), sha256(path)))
    if not apply:
        return
    for source, target in plans:
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
    # Refresh current metadata and reports; leave event files, CSVs and model
    # checkpoints byte-for-byte intact, including their original provenance.
    references = list(RESULTS.rglob("*.json")) + [resource_path('RL/RL') / "README.md"]
    for directory in ("struggling_probe", "struggling_training_20261004", "struggling_pqn_replay_20261004"):
        references.extend(p for p in (resource_path('RL/measurements') / directory).rglob("*")
                          if p.is_file() and p.suffix in (".json", ".md", ".ps1"))
    changed = []
    for path in references:
        original = path.read_text(encoding="utf-8-sig")
        updated = original
        for old, new in replacements:
            updated = updated.replace(old, new)
        if updated != original:
            if path.suffix == ".json":
                json.loads(updated)
            path.write_text(updated, encoding="utf-8")
            changed.append(str(path.relative_to(ROOT)))
    for path, expected in preserved:
        if sha256(path) != expected:
            raise AssertionError(f"Research data changed: {path}")
    report = dict(moves=[dict(source=str(a), destination=str(b)) for a, b in plans],
                  updated_references=changed, verified_unchanged_data_files=len(preserved))
    manifest = resource_path('RL/measurements') / "results_layout_migration_20261004.json"
    manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified {len(preserved)} unchanged checkpoints, CSVs and TensorBoard event files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Apply the printed migration; default only previews")
    migrate(parser.parse_args().apply)
