"""Recover a successful evaluated PQN episode and replay its inputs in the SWF.

The original SWF's physics, obstacles, coin generation and ending are retained.
Only map draws and button edges are supplied from the evaluated episode.
"""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from configs.schema import EnvConfig
from models.mlp import build_model
from tools.benchmark.probe_struggling import BOOT, PROBE, SOURCE
from envs.struggling.env import MODE_NAMES, VectorStrugglingEnv


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def recover(checkpoint_path, seed, episodes, index):
    torch.set_num_threads(1)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(checkpoint["config"]).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    config = replace(EnvConfig(**checkpoint["env_config"]), eval_episodes=episodes)
    if config.game != "struggling":
        raise ValueError("A struggling checkpoint is required")
    env = VectorStrugglingEnv(episodes, config, seed=seed)
    patterns, actions = [], []
    original_fill = env._fill_queue

    def capture(ids):
        original_fill(ids)
        if index in ids:
            patterns.append(env.queue[index, :env.queue_length[index]].tolist())
    env._fill_queue = capture
    obs = env.reset()
    for frame in range(1, (config.eval_max_steps or 12000) + 1):
        batch = model(obs).argmax(dim=1)
        actions.append(int(batch[index]))
        result = env.step(batch)
        obs = result.obs
        if bool(result.terminated[index] | result.truncated[index]):
            if not bool(result.episode_success[index]):
                raise RuntimeError(f"Selected episode {index} did not clear")
            return dict(checkpoint=str(checkpoint_path.resolve()),
                checkpoint_sha256=digest(checkpoint_path),
                checkpoint_global_step=checkpoint["global_step"],
                evaluation_seed=seed, evaluation_num_envs=episodes, episode_index=index,
                frames=frame, blocks=int(result.episode_distance[index]),
                cleared=True, actions=actions, patterns=patterns,
                env_config=checkpoint["env_config"],
                provenance="Greedy PQN actions from original-start vector evaluation; success=goFinish entry")
        if frame % 1000 == 0:
            print(f"Recovering evaluation episode: {frame} frames", flush=True)
    raise RuntimeError("Episode exceeded evaluation limit")


def replay_env(record):
    env = VectorStrugglingEnv(1, EnvConfig(**record["env_config"]), seed=1)
    patterns = iter(record["patterns"])
    def fill(ids):
        for idx in ids:
            pattern = next(patterns)
            env.queue[idx] = 0
            env.queue[idx, :len(pattern)] = pattern
            env.queue_length[idx] = len(pattern)
    env._fill_queue = fill
    return env


def verify_model(record):
    env = replay_env(record)
    for frame, action in enumerate(record["actions"], 1):
        result = env.step(np.array([action]), autoreset=False)
        if bool(result.terminated[0] | result.truncated[0]):
            assert frame == record["frames"] and bool(result.episode_success[0])
            assert int(result.episode_distance[0]) == record["blocks"]
            return
    raise AssertionError("Recovered replay never terminated")


def build(record, output, tools):
    imports = output / "imports"
    # Reuse measured callback instrumentation; the original SetGame class is intact.
    script = PROBE
    maps = json.dumps(record["patterns"], separators=(",", ":"))
    script = script.replace(
        "MapData.prototype.getMap = function(level) { return [2,2,1,3,1,2,2]; };",
        f"_root.replayMaps = {maps};\n_root.replayMapIndex = 0;\n"
        "MapData.prototype.getMap = function(level) {\n"
        "  var pattern = _root.replayMaps[_root.replayMapIndex++];\n"
        '  trace("REPLAY_MAP,"+_root.probeFrame+","+level+","+pattern.join(":"));\n'
        "  return pattern.concat();\n};")
    # Coin layouts stay the original random draws; log them so the score can be checked frame by frame.
    script = script.replace('wrapProbe("gRun_EnterFrame");',
        'var replayGetItem = ItemData.prototype.getItem;\n'
        'ItemData.prototype.getItem = function(map) {\n'
        '  var columns = replayGetItem.apply(this,arguments);\n'
        '  var text = [];\n'
        '  for (var i=0; i<columns.length; i++) { text.push(columns[i].join(":")); }\n'
        '  trace("REPLAY_COINS,"+_root.probeFrame+","+columns.length+","+text.join(";"));\n'
        '  return columns;\n};\n'
        'wrapProbe("gRun_EnterFrame");', 1)
    script = script.replace('trace("STRUGGLE_AFTER,"+_root.probeFrame+",stage,"+probeState(this));',
        'trace("STRUGGLE_AFTER,"+_root.probeFrame+",stage,"+probeState(this));\n'
        '  trace("REPLAY_SCORE,"+_root.probeFrame+","+this.score._num);')
    buttons = json.dumps(record["actions"], separators=(",", ":"))
    script = script.replace("_root.probeFrame = 0;",
        f"_root.replayActions = {buttons};\n_root.replayButton = 0;\n_root.probeFrame = 0;")
    script = script.replace(
        'if (_root.probeFrame==55 || _root.probeFrame==60) { this.onMouseDown(); }\n'
        '  if (_root.probeFrame==56 || _root.probeFrame==80) { this.onMouseUp(); }',
        "var button = _root.replayActions[_root.probeFrame-1];\n"
        "  if (button != _root.replayButton) {\n"
        "    if (button) { this.onMouseDown(); } else { this.onMouseUp(); }\n"
        "    _root.replayButton = button;\n  }")
    script = script.replace('wrapProbe("gameOver");',
        'wrapProbe("gameOver");\nwrapProbe("goFinish");\n'
        'var replayFinish = SetGame.prototype.onFinish;\n'
        'SetGame.prototype.onFinish = function() {\n'
        '  if (this.scope._currentframe==40) { trace("REPLAY_ENDING_SCREEN,"+_root.probeFrame); }\n'
        '  return replayFinish.apply(this,arguments);\n};')
    # The original frame 1 creates this sound manager. Skipping its timeline
    # must still initialize it before SetGame copies scope.sound.
    boot = BOOT.replace("_root.gotoAndStop(21);",
        '_root.sound = new JhSound(_root);\n'
        '    trace("REPLAY_AUDIO_INIT,"+_root.sound.sound.getVolume());\n'
        '    _root.gotoAndStop(21);')
    script = script.replace('trace("STRUGGLE_BOOT");',
        'trace("STRUGGLE_BOOT");\n'
        'var replayAudioTicks = 0;\n'
        '_root.onEnterFrame = function() {\n'
        '  replayAudioTicks++;\n'
        '  if (replayAudioTicks==30 || replayAudioTicks==60) {\n'
        '    trace("REPLAY_AUDIO_PROGRESS,"+replayAudioTicks+","+_root.sound.sound.position);\n'
        '  }\n};')
    for frame, source in ((1, boot), (21, script)):
        dest = imports / f"frame_{frame}" / "DoAction.as"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(source, encoding="utf-8")
    java = next(tools.glob("jre/**/bin/java.exe"))
    target = output / "pqn_episode.swf"
    subprocess.run([str(java), "-jar", str(tools / "ffdec.jar"), "-importScript",
                    str(SOURCE / "gogunbuntu.swf"), str(target), str(imports)], check=True)
    record.update(original_swf_sha256=digest(SOURCE / "gogunbuntu.swf"),
                  replay_swf_sha256=digest(target))


def parse_scores(lines):
    """Coin layouts drawn by the original game, in order, and its displayed score after each stage callback."""
    coins, scores = [], {}
    for line in lines:
        if "REPLAY_COINS," in line:
            _, count, text = line.split("REPLAY_COINS,", 1)[1].split(",")
            columns = text.strip().split(";") if int(count) else []
            coins.append([[int(v) for v in column.split(":") if v] for column in columns])
        elif "REPLAY_SCORE," in line:
            frame, score = line.split("REPLAY_SCORE,", 1)[1].split(",")
            scores[int(frame)] = int(float(score))
    return coins, scores


def supply_coins(coin_score, coins):
    """Make CoinScore use the given layouts instead of its own draws."""
    layouts = iter(coins)

    def draw(choices):
        return next(layouts, [])
    coin_score.draw_columns = draw


def verify_engine(record, log):
    states, deaths, finishes = {}, [], []
    ending = False
    audio_volume, audio_positions = None, []
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    coins, scores = parse_scores(lines)
    for line in lines:
        if "REPLAY_AUDIO_INIT," in line:
            audio_volume = float(line.split("REPLAY_AUDIO_INIT,", 1)[1])
        if "REPLAY_AUDIO_PROGRESS," in line:
            audio_positions.append(float(line.split("REPLAY_AUDIO_PROGRESS,", 1)[1].split(",")[1]))
        if "REPLAY_ENDING_SCREEN," in line:
            ending = True
        if "STRUGGLE_AFTER," not in line:
            continue
        row = line.split("STRUGGLE_AFTER,", 1)[1].split(",")
        frame, callback = int(row[0]), row[1]
        if callback == "gameOver":
            deaths.append(frame)
        if callback == "goFinish":
            finishes.append(frame)
        if 0 < frame < record["frames"]:
            states[frame] = row[2:]
        elif frame == record["frames"] and callback == "stage":
            # Model termination is at finish entry, before later character callbacks.
            states[frame] = row[2:]
    env = replay_env(record)
    supply_coins(env.coin_score, coins)
    errors, maximum = [], 0.
    score_errors = 0
    fields = ("y", "dy", "mode", "click", "tx", "ty", "level", "count", "nextway", "rotation")
    for frame, action in enumerate(record["actions"], 1):
        env.step(np.array([action]), autoreset=False)
        if scores.get(frame) != int(env.coin_score.scores[0]):
            score_errors += 1
            errors.append(dict(frame=frame, field="score", model=int(env.coin_score.scores[0]), engine=scores.get(frame)))
        row = states.get(frame)
        if row is None:
            errors.append(dict(frame=frame, field="missing_engine_frame"))
            continue
        for i, field in enumerate(fields):
            if row[i] == "undefined":
                continue
            expected = getattr(env, field)[0]
            if field == "mode":
                matches = MODE_NAMES[expected] == row[i]
            elif field == "click":
                matches = bool(expected) == (row[i] == "true")
            else:
                error = abs(float(expected) - float(row[i]))
                maximum = max(maximum, error)
                matches = error < 1e-8
            if not matches:
                errors.append(dict(frame=frame, field=field, model=str(expected), engine=row[i]))
        blocks = [b.split(":") for b in row[10].split(";")]
        if [int(b[0]) for b in blocks] != env.block_types[0].tolist():
            errors.append(dict(frame=frame, field="block_types"))
        error = float(np.max(np.abs(np.array([float(b[1]) for b in blocks])-env.block_x[0])))
        maximum = max(maximum, error)
        if error >= 1e-8:
            errors.append(dict(frame=frame, field="block_x", error=error))
        if [int(q) for q in row[11].split(":") if q] != env.queue[0, :env.queue_length[0]].tolist():
            errors.append(dict(frame=frame, field="queue"))
    audio_playing = audio_volume is not None and audio_volume > 0 and any(p > 0 for p in audio_positions)
    return dict(passed=not errors and finishes == [record["frames"]] and not deaths and ending and audio_playing,
        compared_frames=len(states), maximum_numeric_error=maximum,
        death_frames=deaths, finish_frames=finishes, ending_screen_observed=ending,
        swf_sha256=record["replay_swf_sha256"], engine_log=str(log.resolve()),
        flash_sound_volume=audio_volume, flash_sound_positions_ms=audio_positions,
        flash_audio_playback_observed=audio_playing,
        final_score=scores.get(record["frames"]), model_score=int(env.coin_score.scores[0]), score_error_count=score_errors,
        error_count=len(errors), errors=errors[:30],
        scope="Original-start native SWF replay of recorded PQN inputs and evaluated map sequence; original coin randomness retained")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=30001)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--tools", type=Path, default=Path(".proof-deps/ffdec"))
    parser.add_argument("--verify-log", type=Path)
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the SWF from saved maps and actions")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    record_path = args.output / "replay.json"
    if args.verify_log:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        report = verify_engine(record, args.verify_log)
        (args.output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        if not report["passed"]:
            raise SystemExit(1)
    elif args.rebuild:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        verify_model(record)
        build(record, args.output, args.tools)
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print("Rebuilt replay SWF from saved PQN episode", flush=True)
    else:
        if args.checkpoint is None:
            parser.error("--checkpoint is required to prepare a replay")
        record = recover(args.checkpoint, args.seed, args.episodes, args.index)
        verify_model(record)
        build(record, args.output, args.tools)
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in record.items() if k not in ("actions", "patterns")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
