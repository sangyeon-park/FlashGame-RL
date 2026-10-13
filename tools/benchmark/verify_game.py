"""Audit actual Ruffle transitions and greedy PQN actions after one episode."""

from runtime.paths import PROJECT_ROOT, resource_path

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from configs.schema import EnvConfig
from envs.walk_the_stork.env import observations
from models.mlp import build_model
from games.walk_the_stork.simulator.physics import transition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    metadata = json.loads((output/"recording.json").read_text())
    status = json.loads((output/"play_status.json").read_text())
    if hashlib.sha256(Path(metadata["checkpoint"]).read_bytes()).hexdigest() != metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed since gameplay")
    checkpoint = torch.load(metadata["checkpoint"], map_location="cpu", weights_only=False)
    torch.set_num_threads(1)
    model = build_model(checkpoint["config"]).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    env = EnvConfig(**checkpoint["env_config"])
    with (output/"engine_states.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    state = torch.tensor([[0., 1., 1.]], dtype=torch.float64)
    errors = torch.zeros(3, dtype=torch.float64)
    mismatches = []
    safe = 0
    velocities = [1.]
    with torch.no_grad():
        for index, row in enumerate(rows, 1):
            if int(row["frame"]) != index:
                raise ValueError("Missing or repeated engine frame")
            action = int(row["action"])+1
            values = model(observations(state, env.observation_divisor))[0]
            expected = int(values.argmax())
            if action != expected:
                mismatches.append(dict(frame=index, applied=action-1, greedy=expected-1,
                                       state=state[0].tolist(), Q=values.tolist()))
            following, dead = transition(state, torch.tensor([action]))
            actual = torch.tensor([[float(row[k]) for k in ("b", "v", "q")]], dtype=torch.float64)
            errors = torch.maximum(errors, (actual-following).abs()[0])
            if bool(dead) != (row["going"] == "no"):
                raise ValueError(f"Native death check disagrees at frame {index}")
            safe += int(row["going"] == "yes" and -110 <= actual[0, 0] <= 80)
            velocities.append(float(actual[0, 1]))
            state = actual
    native_rows = [line.split("STORK_ROW,", 1)[1].strip().split(",")
                   for line in (output/"ruffle.log").read_text(encoding="utf-8").splitlines()
                   if "STORK_ROW," in line]
    result = dict(completed=status["state"] == "completed", frames=len(rows), safe_frames=safe,
                  terminated=bool(rows and rows[-1]["going"] == "no"),
                  final_state=state[0].tolist(), native_distance_m=float(native_rows[-1][3]),
                  greedy_action_mismatches=len(mismatches), first_mismatches=mismatches[:10],
                  max_one_step_error_b_v_q=errors.tolist(), v_min=min(velocities),
                  v_max=max(velocities), initial_state=[0., 1., 1.],
                  frame_rate=metadata["frame_rate"], buffer_steps=metadata["buffer_steps"],
                  recording=metadata["recording"], saved_model_evaluation=checkpoint["eval"],
                  qualification=metadata["qualification"],
                  policy_inputs_csv="Planned prefixes; only engine_states.csv contains all executed states")
    (output/"verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["completed"] or not result["terminated"] or mismatches or errors.max() > 1e-8:
        raise SystemExit("Episode incomplete or applied policy differs from greedy PQN")


if __name__ == "__main__":
    main()
