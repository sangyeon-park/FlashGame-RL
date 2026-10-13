"""Open the from-start external-planner game and leave all interaction to the user."""
import secrets
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

from external_planner import Planner, server_for

ROOT = Path(__file__).resolve().parent


def main():
    subprocess.run([sys.executable, str(ROOT / "build_feedback_autopilot.py"),
                    "--external-planner", "--adaptive-recovery"], cwd=ROOT, check=True)
    planner = Planner(adaptive_recovery=True)
    token = secrets.token_hex(24)
    server = server_for(planner, token)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    folder = ROOT / "measurements" / "manual_from_start" / datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        subprocess.run([sys.executable, str(ROOT / "launch_logged_autopilot.py"),
                        "--swf", str(ROOT / "emulator/bird_external_planner_wrap.swf"),
                        "--log-dir", str(folder), f"--ruffle-arg=-PstorkPort={server.server_port}",
                        f"--ruffle-arg=-PstorkToken={token}"], cwd=ROOT)
    finally:
        server.shutdown(); server.server_close(); worker.join(timeout=2)


if __name__ == "__main__":
    main()
