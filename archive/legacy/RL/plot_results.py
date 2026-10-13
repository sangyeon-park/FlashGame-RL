"""Standalone scientific training plots from TensorBoard events."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def event_curve(events, tag):
    if tag not in events.Tags()["scalars"]:
        return [], []
    values = {row.step: row.value for row in events.Scalars(tag)}
    points = sorted(values.items())
    return [step/1e6 for step, _ in points], [value for _, value in points]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    run = args.run_directory
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(run/"tensorboard"), size_guidance={"scalars": 0}).Reload()
    metadata = json.loads((run/"config.json").read_text(encoding="utf-8"))
    algorithm = metadata.get("algorithm", "pqn")
    struggling = metadata.get("game", "walk-the-stork") == "struggling"
    game = "Gogunbuntu (normal)" if struggling else "Walk-the-Stork"
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    primary = "eval/score"
    if primary not in events.Tags()["scalars"] and not struggling:
        primary = "eval/distance_m"  # Historical stork runs before the score rename.
    axes[0, 0].plot(*event_curve(events, primary), marker="o", markersize=3, label="Greedy evaluation")
    axes[0, 0].set_ylabel("Game score" if struggling else "Distance (m)")
    axes[0, 0].set_title("Performance")
    axes[0, 0].legend(fontsize=8)
    q_steps, q_values = event_curve(events, "eval/q")
    axes[0, 1].plot(q_steps, [q-1 if struggling else q for q in q_values], marker="o", markersize=3)
    axes[0, 1].set_ylabel("Mean level (0 to 6)" if struggling else "Difficulty q")
    axes[0, 1].set_title("Difficulty reached")
    axes[1, 0].plot(*event_curve(events, "train/loss"), linewidth=.7)
    if algorithm != "ppo":
        axes[1, 0].set_yscale("symlog", linthresh=1e-12)
    axes[1, 0].set_ylabel("Total PPO loss" if algorithm == "ppo" else "TD loss")
    axes[1, 0].set_title(f"{algorithm.upper()} rollout loss")
    exploration = "policy_entropy" if algorithm == "ppo" else "epsilon"
    axes[1, 1].plot(*event_curve(events, "train/"+exploration))
    axes[1, 1].set_ylabel("Policy entropy" if algorithm == "ppo" else "Epsilon")
    axes[1, 1].set_title("Exploration")
    for axis in axes.flat:
        axis.set_xlabel("Total environment transitions (millions)")
        axis.grid(alpha=.2)
    figure.suptitle(f"{game} {algorithm.upper()} | equation model, not engine gameplay", fontsize=13)
    output = run/"training_curves.png"
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(output.resolve())


if __name__ == "__main__":
    main()
