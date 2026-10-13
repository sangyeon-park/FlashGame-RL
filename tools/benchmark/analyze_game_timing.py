"""Summarize measured per-frame PQN/Ruffle latency, excluding warmup."""

from runtime.paths import PROJECT_ROOT, resource_path

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    with (args.output/"timing.csv").open(newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]
    rows = [row for row in rows if row["frame"] > args.warmup]
    if not rows:
        raise SystemExit("No timing samples remain after warmup")
    metrics = {}
    for key in rows[0]:
        if key != "frame":
            metrics[key] = [row[key] for row in rows]
    metrics["outside_server_to_callback_ms"] = [
        row["request_to_callback_ms"]-row["server_total_ms"] for row in rows]
    metrics["server_other_ms"] = [
        row["server_total_ms"]-row["model_ms"]-row["observation_action_ms"] for row in rows]
    if "previous_apply_to_request_ms" in rows[0]:
        metrics["cycle_components_ms"] = [sum(row[key] for key in (
            "previous_apply_to_request_ms", "request_to_callback_ms",
            "client_decode_ms", "ready_to_apply_ms")) for row in rows]
    walls = {}
    for line in (args.output/"ruffle.log").read_text(encoding="utf-8").splitlines():
        if "STORK_ROW," in line:
            parts = line.split("STORK_ROW,", 1)[1].split(",")
            walls[int(parts[1])] = int(parts[2])
    metrics["physics_frame_interval_ms"] = [walls[int(row["frame"])]-walls[int(row["frame"])-1]
        for row in rows if int(row["frame"])-1 in walls]
    summary = {key: dict(mean=float(np.mean(values)), median=float(np.median(values)),
                        p95=float(np.percentile(values, 95)), minimum=float(np.min(values)),
                        maximum=float(np.max(values))) for key, values in metrics.items()}
    result = dict(samples=len(rows), warmup_frames_excluded=args.warmup, units="milliseconds",
                  timing=summary,
                  physics_fps=1000/summary["physics_frame_interval_ms"]["mean"],
                  caveat="AS getTimer has 1ms resolution. Outside-server residual includes local HTTP, "
                         "thread dispatch and Ruffle callback scheduling; it is not pure network latency.")
    (args.output/"timing_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
