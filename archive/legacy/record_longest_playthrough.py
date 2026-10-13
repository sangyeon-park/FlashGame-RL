"""Record the longest reproducible real-engine survival diagnostic.

The recording deliberately identifies its provenance in recording.json: it resumes
from frame 178838, so it is not a from-title-screen distance record.
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FFMPEG = Path(r"C:\Program Files\BlueStacks_msi5\ffmpeg.exe")
UPDATES = 43668


def ruffle_pid():
    output = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-Process ruffle -ErrorAction SilentlyContinue | "
         "Select-Object -First 1 -ExpandProperty Id)"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    return int(output) if output.isdigit() else None


def send_start(pid):
    # Bringing only the Ruffle process forward prevents Space from going to the
    # terminal. The game needs one Space to prepare and one to begin.
    command = (
        "$shell=New-Object -ComObject WScript.Shell; "
        f"$null=$shell.AppActivate({pid}); Start-Sleep -Milliseconds 800; "
        "$shell.SendKeys(' '); Start-Sleep -Milliseconds 1200; $shell.SendKeys(' ')"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", command], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=UPDATES)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--adaptive-recovery", action="store_true")
    parser.add_argument("--no-auto-start", action="store_true",
                        help="Leave the two Space presses to the operator.")
    args = parser.parse_args()
    if not FFMPEG.exists():
        raise SystemExit(f"FFmpeg not found: {FFMPEG}")

    output = ROOT / "measurements" / "playthrough_videos" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    movie = output / f"external_planner_{args.steps}_updates.mp4"
    (output / "recording.json").write_text(json.dumps({
        "selection": "requested real-engine survival diagnostic",
        "planned_updates": args.steps,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "adaptive_recovery": args.adaptive_recovery,
        "provenance": (f"Injected-state async-feedback diagnostic from checkpoint {args.checkpoint}; "
                       "not a from-start distance record.") if args.checkpoint else
                      "Injected-state async-feedback diagnostic from frame 178838; not a from-start distance record.",
        "capture": "Ruffle window, 30 fps, no mouse, MPEG-4 MP4",
    }, indent=2), encoding="utf-8")

    verify_command = [sys.executable, str(ROOT / "verify_external_planner.py"),
                      "--steps", str(args.steps)]
    if args.checkpoint:
        verify_command += ["--checkpoint", str(args.checkpoint)]
    if args.adaptive_recovery:
        verify_command += ["--adaptive-recovery"]
    verify = subprocess.Popen(verify_command, cwd=ROOT)
    try:
        deadline = time.monotonic() + 45
        pid = None
        while time.monotonic() < deadline and pid is None:
            pid = ruffle_pid()
            time.sleep(0.25)
        if pid is None:
            raise RuntimeError("Ruffle did not open within 45 seconds")
        # Ruffle uses the SWF file name in its window title.
        capture = subprocess.Popen([str(FFMPEG), "-hide_banner", "-y", "-f", "gdigrab",
                                    "-framerate", "30", "-draw_mouse", "0", "-i",
                                    "title=Ruffle - bird_external_planner_wrap_resume.swf",
                                    "-c:v", "mpeg4", "-q:v", "4", str(movie)], cwd=ROOT)
        try:
            time.sleep(1.5)
            if capture.poll() is not None:
                raise RuntimeError("FFmpeg could not attach to the Ruffle window")
            if not args.no_auto_start:
                send_start(pid)
            result = verify.wait()
        finally:
            capture.terminate()
            capture.wait(timeout=15)
        if result:
            raise SystemExit(result)
    finally:
        if verify.poll() is None:
            verify.terminate()
            verify.wait(timeout=15)
    print(movie)


if __name__ == "__main__":
    main()
