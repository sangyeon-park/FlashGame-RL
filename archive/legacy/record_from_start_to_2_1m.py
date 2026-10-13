"""Run the external MPC from the title screen and record until 2,100,000 m or death."""
import csv
import json
import secrets
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from external_planner import Planner, server_for


ROOT = Path(__file__).resolve().parent
FFMPEG = Path(r"C:\Program Files\BlueStacks_msi5\ffmpeg.exe")
TARGET_M = 2_100_000


def ruffle_pid():
    command = "(Get-Process ruffle -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Id)"
    value = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True,
                           text=True).stdout.strip()
    return int(value) if value.isdigit() else None


def start_game(pid):
    command = ("$shell=New-Object -ComObject WScript.Shell; "
               f"$null=$shell.AppActivate({pid}); Start-Sleep -Milliseconds 800; "
               "$shell.SendKeys(' '); Start-Sleep -Milliseconds 1200; $shell.SendKeys(' ')")
    subprocess.run(["powershell", "-NoProfile", "-Command", command], check=True)


def last_row(csv_path):
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return None
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return rows[-1] if rows else None


def main():
    if not FFMPEG.exists():
        raise SystemExit(f"FFmpeg not found: {FFMPEG}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_dir = ROOT / "measurements" / "playthrough_videos" / stamp
    video_dir.mkdir(parents=True, exist_ok=False)
    movie = video_dir / "from_start_to_2100000m.mp4"
    (video_dir / "recording.json").write_text(json.dumps({
        "selection": "from-title-screen external MPC attempt",
        "target_distance_m": TARGET_M,
        "provenance": "No state injection. The run starts from the game title screen.",
        "capture": "Ruffle window, 30 fps, no mouse, MPEG-4 MP4",
    }, indent=2), encoding="utf-8")

    subprocess.run([sys.executable, str(ROOT / "build_feedback_autopilot.py"),
                    "--external-planner", "--adaptive-recovery"], cwd=ROOT, check=True)
    swf = ROOT / "emulator" / "bird_external_planner_wrap.swf"
    log_dir = ROOT / "measurements" / "from_start_2_1m" / stamp
    planner = Planner(adaptive_recovery=True)
    token = secrets.token_hex(24)
    server = server_for(planner, token)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    launch = subprocess.Popen([sys.executable, str(ROOT / "launch_logged_autopilot.py"),
                               "--swf", str(swf), "--log-dir", str(log_dir),
                               f"--ruffle-arg=-PstorkPort={server.server_port}",
                               f"--ruffle-arg=-PstorkToken={token}"], cwd=ROOT)
    capture = None
    reached = False
    try:
        deadline = time.monotonic() + 45
        pid = None
        while time.monotonic() < deadline and pid is None:
            pid = ruffle_pid()
            time.sleep(.25)
        if pid is None:
            raise RuntimeError("Ruffle did not open within 45 seconds")
        capture = subprocess.Popen([str(FFMPEG), "-hide_banner", "-y", "-f", "gdigrab",
                                    "-framerate", "30", "-draw_mouse", "0", "-i",
                                    "title=Ruffle - bird_external_planner_wrap.swf",
                                    "-c:v", "mpeg4", "-q:v", "4", str(movie)], cwd=ROOT)
        time.sleep(1.5)
        if capture.poll() is not None:
            raise RuntimeError("FFmpeg could not attach to the Ruffle window")
        start_game(pid)
        states = log_dir / "states.csv"
        while launch.poll() is None:
            row = last_row(states)
            if row and int(row["distance_m"]) >= TARGET_M:
                reached = True
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
                break
            time.sleep(1)
        launch.wait(timeout=30)
    finally:
        if capture and capture.poll() is None:
            capture.terminate()
            capture.wait(timeout=15)
        if launch.poll() is None:
            launch.terminate()
            launch.wait(timeout=15)
        server.shutdown(); server.server_close(); worker.join(timeout=2)
        row = last_row(log_dir / "states.csv")
        (log_dir / "summary.json").write_text(json.dumps({
            "verdict": "TARGET_REACHED" if reached else "ENDED_BEFORE_TARGET",
            "target_distance_m": TARGET_M,
            "final_row": row,
            "reached": reached,
            "run_kind": "from_start_gameplay",
            "network_planner_stats": planner.stats,
        }, indent=2), encoding="utf-8")
    print(movie)
    print(log_dir / "summary.json")


if __name__ == "__main__":
    main()
