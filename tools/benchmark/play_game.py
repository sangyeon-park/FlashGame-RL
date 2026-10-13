"""Run a saved PQN on actual Ruffle state for one from-start episode."""

from runtime.paths import PROJECT_ROOT, resource_path

import argparse
import csv
import hashlib
import json
import math
import os
import secrets
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import torch

from configs.schema import EnvConfig
from envs.walk_the_stork.env import observations
from models.mlp import build_model
from games.walk_the_stork.simulator.physics import transition
from training.checkpoints import write_json

ROOT = PROJECT_ROOT
FFMPEG = Path(r"C:\Program Files\BlueStacks_msi5\ffmpeg.exe")


def decode(value):
    hi, lo, exponent = map(int, value.split(","))
    return math.copysign(math.ldexp(abs(hi)*67108864+lo, exponent), hi) if hi else 0.


def encode(value):
    if value == 0:
        return "0,0,0"
    mantissa, exponent = math.frexp(abs(value))
    hi, lo = divmod(int(math.ldexp(mantissa, 53)), 67108864)
    return f"{hi if value > 0 else -hi},{lo},{exponent-53}"


def build(output):
    cache = Path(os.environ["TEMP"])/"walk-stork-ffdec"
    java = next(cache.glob("jre/**/bin/java.exe"))
    bridge = (resource_path('RL/RL/pqn_bridge.as')).read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="stork-pqn-build-") as temp:
        for source in (resource_path('RL/autopilot_scripts')).rglob("*.as"):
            text = source.read_text(encoding="utf-8")
            if "enterFrame" in source.name:
                start = text.index("   if(getTimer()")
                end = text.index("   _root.xx += xs;")
                # Original SWF updates every enterFrame, with no 33ms gate.
                text = text[:start] + '   if(going == "yes" && !pqnBeforeStep()) { return; }\n' + text[end:]
                start = text.index("      autoBestDistance =")
                end = text.index("      if(autoAction == -1)", start)
                text = text[:start] + "      autoAction = pqnAction;\n" + text[end:]
                marker = '   if(going == "no" && _currentframe < 19)'
                text = text.replace(marker, '''   if(autoFrame > pqnLastTrace) {
      trace("PQN_EXACT," + autoFrame + ";" + pqnEncode(going == "no" ? autoPreAngle : body._rotation) + ";" +
         pqnEncode(bs) + ";" + pqnEncode(bi) + ";" + going + ";" + autoAction + ";" + pqnEncode(_rotation));
      pqnLastTrace = autoFrame;
      pqnAfterStep();
   }
''' + marker)
            else:
                end = text.rfind("}")
                text = text[:end] + "pqnLastTrace = 0;\n" + bridge + "\n" + text[end:]
            target = Path(temp)/source.relative_to(resource_path('RL/autopilot_scripts'))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        starter = Path(temp)/"frame_1/DoAction.as"
        starter.parent.mkdir(parents=True, exist_ok=True)
        starter.write_text('''stop();
trace("PQN_BOOT," + _root.pqnAutoStart);
onEnterFrame = function() {
   if(_root.pqnAutoStart == "1" && _root._framesloaded >= _root._totalframes) {
      delete onEnterFrame;
      _root.gotoAndStop(7);
      trace("PQN_STARTED," + _root._currentframe + "," + _root._totalframes + "," + _root.stork);
   }
};
''',
                           encoding="utf-8")
        subprocess.run([str(java), "-jar", str(cache/"ffdec.jar"), "-importScript",
                        str(resource_path('RL/emulator/bird.swf')), str(output/"pqn_online.swf"), temp],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-rate", type=float, default=30.)
    parser.add_argument("--buffer-steps", type=int, default=1)
    parser.add_argument("--profile-steps", type=int, default=0,
                        help="Measure timing and stop after this many physics frames (buffer-steps 1 only)")
    parser.add_argument("--record", action="store_true", help="Optionally capture the Ruffle window")
    parser.add_argument("--auto-start", action="store_true",
                        help="Enter the native gameplay frame without keyboard input; no state injection")
    args = parser.parse_args()
    if args.buffer_steps < 1 or args.frame_rate <= 0:
        parser.error("buffer-steps and frame-rate must be positive")
    if args.profile_steps < 0 or (args.profile_steps and args.buffer_steps != 1):
        parser.error("profile-steps requires buffer-steps 1 and a nonnegative count")
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    env_cfg = EnvConfig(**checkpoint["env_config"])
    if env_cfg.game != "walk-the-stork":
        parser.error("play_game currently supports walk-the-stork only; use training.evaluate for struggling model evaluation")
    model = build_model(cfg).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    build(output)
    token = secrets.token_hex(24)
    rows = []
    engine = []
    error = []
    server_timings = []
    client_timings = []
    metadata = dict(checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        saved_evaluation=checkpoint["eval"], env_config=checkpoint["env_config"],
        original_swf_sha256=hashlib.sha256((resource_path('RL/emulator/bird.swf')).read_bytes()).hexdigest(),
        modified_swf_sha256=hashlib.sha256((output/"pqn_online.swf").read_bytes()).hexdigest(),
        mode="actual-state PQN with guarded action buffer; no state injection",
        request_schedule="Request immediately after consuming the buffer, from the updated actual state",
        buffer_steps=args.buffer_steps,
        profile_steps=args.profile_steps,
        frame_rate=args.frame_rate, recording=bool(args.record), auto_start=args.auto_start,
        qualification="Original native physics with input/trace hooks; waits if next action is not ready",
        started_at=datetime.now().astimezone().isoformat())
    write_json(output/"recording.json", metadata)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *unused):
            pass

        def do_GET(self):
            handler_started = time.perf_counter()
            model_ms = 0.
            observation_action_ms = 0.
            try:
                query = parse_qs(urlparse(self.path).query)
                if query["token"][0] != token:
                    raise ValueError("bad token")
                frame = int(query["frame"][0])
                b, v, q, outer = (decode(query[key][0]) for key in ("b", "v", "q", "o"))
                state = torch.tensor([[b, v, q]], dtype=torch.float64)
                actions, angles, velocities, scales = [], [], [], []
                started = time.perf_counter()
                with torch.no_grad():
                    for offset in range(args.buffer_steps):
                        b, v, q = state[0].tolist()
                        obs_started = time.perf_counter()
                        obs = observations(state, env_cfg.observation_divisor)
                        model_started = time.perf_counter()
                        values = model(obs)[0]
                        model_finished = time.perf_counter()
                        action = int(values.argmax().item())
                        action_finished = time.perf_counter()
                        model_ms += (model_finished-model_started)*1000.
                        observation_action_ms += ((model_started-obs_started)+(action_finished-model_finished))*1000.
                        following, terminated = transition(state, torch.tensor([action]))
                        rows.append([frame+offset, b, v, q, outer if offset == 0 else b/3., action-1, *values.tolist(),
                                     *following[0].tolist(), bool(terminated.item()),
                                     (time.perf_counter()-started)*1000.])
                        actions.append(str(action))
                        angles.append(encode(b)); velocities.append(encode(v)); scales.append(encode(q))
                        state = following
                        if terminated.item():
                            break
                response = urlencode(dict(ok=1, frame=frame, actions="".join(actions),
                    angles="|".join(angles), velocities="|".join(velocities),
                    scales="|".join(scales))).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/x-www-form-urlencoded")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
                if args.profile_steps:
                    server_timings.append([frame, model_ms, observation_action_ms,
                                           (time.perf_counter()-handler_started)*1000.])
            except Exception as failure:
                error.append(repr(failure))
                self.send_error(500)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    process_env = dict(os.environ, RUST_LOG="info,avm_trace=info", RUST_LOG_STYLE="never")
    swf = output/"pqn_online.swf"
    ruffle = subprocess.Popen([str(resource_path('RL/emulator/ruffle.exe')), "--width", "1100",
        "--height", "800", "--frame-rate", str(args.frame_rate),
        f"-PpqnAutoStart={int(args.auto_start)}",
        f"-PpqnProfile={int(bool(args.profile_steps))}",
        f"-PpqnPort={server.server_port}", f"-PpqnToken={token}", str(swf)],
        env=process_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1)
    stopped = threading.Event()
    final = threading.Event()

    def read_trace():
        with (output/"ruffle.log").open("w", encoding="utf-8") as log:
            for line in ruffle.stdout:
                log.write(line)
                if not engine:
                    log.flush()
                if "PQN_FAULT," in line:
                    error.append(line.strip())
                    stopped.set()
                if "PQN_TIMING," in line:
                    fields = line.split("PQN_TIMING,", 1)[1].strip().split(";")
                    client_timings.append([int(value) for value in fields])
                if "PQN_EXACT," in line:
                    parts = line.split("PQN_EXACT,", 1)[1].strip().split(";")
                    frame = int(parts[0])
                    state = [decode(part) for part in parts[1:4]]
                    engine.append([frame, *state, parts[4], int(parts[5]), decode(parts[6])])
                    if frame % 900 == 0:
                        log.flush()
                        write_json(output/"play_status.json", dict(state="playing", frame=frame,
                                   q=state[2], ruffle_pid=ruffle.pid))
                    if parts[4] == "no":
                        final.set()
                        break
                    if args.profile_steps and frame >= args.profile_steps:
                        break
        stopped.set()

    reader = threading.Thread(target=read_trace, daemon=True)
    reader.start()
    capture_log = None
    capture = None
    movie = output/"episode.mp4"
    try:
        if args.record:
            time.sleep(6)
            capture_log = (output/"capture.log").open("w", encoding="utf-8")
            capture = subprocess.Popen([str(FFMPEG), "-hide_banner", "-y", "-f", "gdigrab",
                "-framerate", "30", "-draw_mouse", "0", "-i", "title=Ruffle - pqn_online.swf",
                "-c:v", "mpeg4", "-q:v", "4", str(movie)], stdin=subprocess.PIPE,
                stdout=capture_log, stderr=capture_log, text=True)
            time.sleep(2)
            if capture.poll() is not None:
                raise RuntimeError("Window recording failed; see capture.log")
        write_json(output/"play_status.json", dict(state="starting" if args.auto_start else "ready_for_space",
                                                  ruffle_pid=ruffle.pid))
        print("STARTED" if args.auto_start else "READY: press Space twice in Ruffle.", flush=True)
        deadline = time.monotonic()+7200
        startup_deadline = time.monotonic()+45
        while not stopped.wait(1):
            if not rows and time.monotonic() > startup_deadline and args.auto_start:
                raise RuntimeError("Auto-start did not reach the first policy request")
            if time.monotonic() > deadline or ruffle.poll() is not None:
                raise RuntimeError("Episode timeout or game closed")
        if args.record:
            time.sleep(4)
    finally:
        if capture is not None and capture.poll() is None:
            capture.communicate("q\n", timeout=20)
        if capture_log is not None:
            capture_log.close()
        if ruffle.poll() is None:
            ruffle.terminate()
            ruffle.wait(timeout=15)
        server.shutdown()
        server.server_close()
        reader.join(timeout=3)
        with (output/"policy_inputs.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "b", "v", "q", "outer", "action", "Q_left", "Q_none",
                "Q_right", "pred_b", "pred_v", "pred_q", "pred_dead", "plan_elapsed_ms"])
            writer.writerows(rows)
        with (output/"engine_states.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "b", "v", "q", "going", "action", "outer"])
            writer.writerows(engine)
        if args.profile_steps:
            client_by_frame = {row[0]: row[1:] for row in client_timings}
            with (output/"timing.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["frame", "model_ms", "observation_action_ms", "server_total_ms",
                                 "request_to_callback_ms", "client_decode_ms", "ready_to_apply_ms",
                                 "previous_apply_to_request_ms"])
                for row in server_timings:
                    if row[0] in client_by_frame:
                        writer.writerow(row+client_by_frame[row[0]])
        profiled = bool(args.profile_steps and len(engine) >= args.profile_steps)
        write_json(output/"play_status.json", dict(state="completed" if final.is_set() else "profiled" if profiled else "failed",
            frames=len(engine), last_state=engine[-1] if engine else None, errors=error,
            video=str(movie) if args.record else None, ruffle_pid=ruffle.pid))
    print(output/"play_status.json", flush=True)


if __name__ == "__main__":
    main()
