"""Record a title-screen-to-2.1M attempt with Ruffle-only audio via OBS."""
import asyncio
import argparse
import csv
import json
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import websockets

from external_planner import Planner, server_for

ROOT = Path(__file__).resolve().parent
TARGET_M = 2_100_000
OBS_URL = "ws://127.0.0.1:4455"


async def obs_request(kind, data=None):
    async with websockets.connect(OBS_URL) as ws:
        await ws.recv()
        await ws.send(json.dumps({"op": 1, "d": {"rpcVersion": 1, "eventSubscriptions": 0}}))
        await ws.recv()
        await ws.send(json.dumps({"op": 6, "d": {"requestType": kind, "requestId": kind,
                                                    "requestData": data or {}}}))
        response = json.loads(await ws.recv())
        if not response["d"]["requestStatus"]["result"]:
            raise RuntimeError(f"OBS {kind}: {response}")
        return response["d"].get("responseData", {})


def obs(kind, data=None):
    return asyncio.run(obs_request(kind, data))


def ruffle_pid():
    value = subprocess.run(["powershell", "-NoProfile", "-Command",
        "(Get-Process ruffle -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Id)"],
        capture_output=True, text=True).stdout.strip()
    return int(value) if value.isdigit() else None


def start_game(pid):
    command = ("$shell=New-Object -ComObject WScript.Shell; "
               f"$null=$shell.AppActivate({pid}); Start-Sleep -Milliseconds 800; "
               "$shell.SendKeys(' '); Start-Sleep -Milliseconds 1200; $shell.SendKeys(' ')")
    subprocess.run(["powershell", "-NoProfile", "-Command", command], check=True)


def last_row(path):
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return rows[-1] if rows else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-start", action="store_true",
                        help="Wait for the operator to press Space; begin recording on first game update.")
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_dir = ROOT / "measurements" / "playthrough_videos" / stamp
    video_dir.mkdir(parents=True, exist_ok=False)
    target_movie = video_dir / "from_start_to_2100000m_ruffle_audio_only.mp4"
    (video_dir / "recording.json").write_text(json.dumps({
        "selection": "from-title-screen external MPC attempt",
        "target_distance_m": TARGET_M,
        "provenance": "No state injection. The run starts from the game title screen.",
        "capture": "OBS Ruffle Window + Ruffle-only Application Audio Capture; desktop and microphone muted.",
    }, indent=2), encoding="utf-8")

    # The OBS collection was explicitly configured with only these two sources.
    for source in obs("GetInputList")["inputs"]:
        obs("SetInputMute", {"inputName": source["inputName"],
                               "inputMuted": source["inputName"] != "Ruffle Audio"})
    if obs("GetRecordStatus")["outputActive"]:
        raise RuntimeError("OBS is already recording")

    subprocess.run([sys.executable, str(ROOT / "build_feedback_autopilot.py"),
                    "--external-planner", "--adaptive-recovery"], cwd=ROOT, check=True)
    swf = ROOT / "emulator" / "bird_external_planner_wrap.swf"
    log_dir = ROOT / "measurements" / "from_start_2_1m" / stamp
    planner = Planner(adaptive_recovery=True)
    token = secrets.token_hex(24)
    server = server_for(planner, token)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    launch = subprocess.Popen([sys.executable, str(ROOT / "launch_logged_autopilot.py"), "--swf", str(swf),
                               "--log-dir", str(log_dir), f"--ruffle-arg=-PstorkPort={server.server_port}",
                               f"--ruffle-arg=-PstorkToken={token}"], cwd=ROOT)
    recording = False
    reached = False
    output_path = None
    try:
        deadline = time.monotonic() + 45
        pid = None
        while time.monotonic() < deadline and pid is None:
            pid = ruffle_pid(); time.sleep(.25)
        if pid is None:
            raise RuntimeError("Ruffle did not open within 45 seconds")
        states = log_dir / "states.csv"
        if args.manual_start:
            print("Ruffle is ready. Press Space twice yourself; recording begins at the first game update.", flush=True)
            while launch.poll() is None and last_row(states) is None:
                time.sleep(.1)
        else:
            start_game(pid)
        if launch.poll() is None:
            obs("StartRecord"); recording = True
        while launch.poll() is None:
            row = last_row(states)
            if row and int(row["distance_m"]) >= TARGET_M:
                reached = True
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
                break
            time.sleep(1)
        launch.wait(timeout=30)
    finally:
        if recording:
            result = obs("StopRecord")
            output_path = Path(result["outputPath"])
            if output_path.exists():
                shutil.move(str(output_path), target_movie)
        if launch.poll() is None:
            launch.terminate(); launch.wait(timeout=15)
        server.shutdown(); server.server_close(); worker.join(timeout=2)
        row = last_row(log_dir / "states.csv")
        (log_dir / "summary.json").write_text(json.dumps({
            "verdict": "TARGET_REACHED" if reached else "ENDED_BEFORE_TARGET",
            "target_distance_m": TARGET_M, "final_row": row, "reached": reached,
            "run_kind": "from_start_gameplay", "recording": str(target_movie),
            "planner_stats": planner.stats,
        }, indent=2), encoding="utf-8")
    print(target_movie)
    print(log_dir / "summary.json")


if __name__ == "__main__":
    main()
