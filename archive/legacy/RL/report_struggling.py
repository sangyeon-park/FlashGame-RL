"""Audit completed requested runs and evaluate best/final on unseen map draws."""
import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .config import EnvConfig
from .model import build_model
from .struggling import evaluate_struggling
from .train_pqn import write_json


def summarize(evaluation):
    records = evaluation["episodes"]
    frames = np.array([r["safe_frames"] for r in records], dtype=float)
    n = len(records)
    cleared = sum(r["cleared"] for r in records)
    z = 1.96
    p = cleared/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    se = float(frames.std(ddof=1)/math.sqrt(n)) if n > 1 else 0.
    return dict(episodes=n, mean_safe_frames=float(frames.mean()),
        median_safe_frames=float(np.median(frames)), mean_frames_ci95=[float(frames.mean()-z*se), float(frames.mean()+z*se)],
        clears=cleared, clear_rate=p, clear_rate_wilson_ci95=[max(0., center-half), min(1., center+half)],
        mean_blocks=evaluation["mean_blocks"], mean_return=evaluation["ep_return"],
        mean_level=evaluation["q"]-1, deaths_by_level={str(level): sum(int(r["level"]) == level and not r["cleared"] for r in records) for level in range(7)},
        any_truncation=evaluation["truncated"])


def wait_for_runs(runs):
    # Retain OS handles, so a later PID reuse cannot impersonate a training job.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.WaitForSingleObject.restype = ctypes.c_ulong
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handles = [(r, kernel.OpenProcess(0x100000, False, r["pid"])) for r in runs]
    try:
        for run, handle in handles:
            if handle:
                while kernel.WaitForSingleObject(handle, 30000) == 258:
                    print(f"Waiting for {run['algorithm']} training PID {run['pid']}", flush=True)
            yield run
    finally:
        for _, handle in handles:
            if handle:
                kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("measurements/struggling_probe/training_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("measurements/struggling_training_20261004"))
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=30001)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    runs = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    common_random = None
    for run in (wait_for_runs(runs) if args.wait else runs):
        directory = Path(run["output"])
        status = json.loads((directory/"status.json").read_text(encoding="utf-8"))
        metadata = json.loads((directory/"config.json").read_text(encoding="utf-8"))
        config = metadata["config"]
        assert status["state"] == "completed", (run["algorithm"], status["state"])
        assert metadata["requested_total_timesteps"] == 24000000
        assert status["global_step"] == metadata["total_timesteps"] == 23998464
        assert metadata["game"] == "struggling"
        assert config["algorithm"] == run["algorithm"]
        assert (config["num_envs"], config["num_steps"], config["num_minibatches"], config["update_epochs"], config["learning_rate"]) == (128, 32, 32, 2, .00025)
        assert (config["observation_dim"], config["action_dim"]) == (167, 2)
        assert metadata["env_config"]["alive_reward"] == .01 and metadata["env_config"]["death_reward"] == -1
        if run["algorithm"] == "pqn":
            assert config["final_epsilon"] == .001
        else:
            assert "final_epsilon" not in config
        env = EnvConfig(**dict(metadata["env_config"], eval_episodes=args.episodes))
        if common_random is None:
            common_random = evaluate_struggling(None, env, random_policy=True, seed=args.seed)
            write_json(args.output/"random_policy.json", common_random)
        report = dict(algorithm=run["algorithm"], run_directory=str(directory.resolve()),
                      audit_passed=True, requested_steps=24000000, actual_steps=status["global_step"],
                      elapsed_seconds=status["elapsed_seconds"], config=config, evaluations={},
                      resume_history=metadata.get("resume_history", []))
        torch.manual_seed(config["seed"])
        initial = build_model(config)
        initial_eval = evaluate_struggling(initial, env, seed=args.seed)
        write_json(args.output/f"{run['algorithm']}_untrained.json", initial_eval)
        report["evaluations"]["untrained"] = summarize(initial_eval)
        for name in ("best", "final"):
            path = directory/f"{name}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            model = build_model(checkpoint["config"])
            model.load_state_dict(checkpoint["model_state_dict"])
            assert checkpoint["env_config"]["game"] == "struggling"
            if name == "final":
                assert checkpoint["global_step"] == 23998464
            evaluation = evaluate_struggling(model, env, seed=args.seed)
            write_json(args.output/f"{run['algorithm']}_{name}_heldout.json", evaluation)
            report["evaluations"][name] = dict(checkpoint_step=checkpoint["global_step"],
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **summarize(evaluation))
            print(run["algorithm"], name, json.dumps(report["evaluations"][name]), flush=True)
        report["training_episode_count"] = status["episodes"]
        report["training_finish_entries"] = status.get("training_finish_entries")
        learned = report["evaluations"]["best"]["mean_frames_ci95"][0] > report["evaluations"]["untrained"]["mean_frames_ci95"][1]
        report["learning_detected_against_untrained"] = bool(learned)
        write_json(args.output/f"{run['algorithm']}_summary.json", report)
        reports.append(report)
    summary = dict(scope="Normal-mode internal-state mathematical model; finish means goFinish entry. No trained-policy engine playback.",
        heldout_seed=args.seed, episodes_per_policy=args.episodes, random_baseline=summarize(common_random), runs=reports)
    write_json(args.output/"summary.json", summary)
    lines = ["# 고군분투 PQN / PPO 학습 결과", "", summary["scope"], "",
        f"별도 맵 seed={args.seed}, 정책당 {args.episodes}개 greedy 에피소드. 학습·체크포인트 선택에 쓰지 않은 seed다.", "",
        "| 정책 | 평균 생존 프레임 | 평균 블록 수 | 엔딩 진입 |", "|---|---:|---:|---:|"]
    base = summary["random_baseline"]
    lines.append(f"| 무작위 | {base['mean_safe_frames']:.1f} | {base['mean_blocks']:.1f} | {base['clears']}/{args.episodes} |")
    for report in reports:
        for name, row in report["evaluations"].items():
            lines.append(f"| {report['algorithm'].upper()} {name} | {row['mean_safe_frames']:.1f} | {row['mean_blocks']:.1f} | {row['clears']}/{args.episodes} |")
    for report in reports:
        lines.extend(["", f"{report['algorithm'].upper()}: 요청 24,000,000 / 실제 {report['actual_steps']:,}스텝, "
            f"소요 {report['elapsed_seconds']/60:.1f}분, 학습 중 엔딩 진입 {report['training_finish_entries']}회. "
            f"초기 모델 대비 평균 생존 개선의 95% 구간 분리 여부: {report['learning_detected_against_untrained']}.",
            f"실행 폴더: `{report['run_directory']}`", ""])
        if report["resume_history"]:
            lines.append("Windows 상태 파일 교체 오류 뒤 체크포인트의 모델/optimizer와 누적 스텝을 복구했다. "
                         "레거시 체크포인트에는 환경/RNG 상태가 없어 진행 중 에피소드와 RNG는 재시작했다. resume_history에 출처를 기록했다.")
    lines.extend(["256회에서 성공 0회도 성공 가능성 0의 증명은 아니다. summary.json에 Wilson 구간을 함께 기록했다.",
                  "검증 범위와 MDP 정의는 RL/STRUGGLING_MDP.md, 재현 명령은 각 config.json 및 training_manifest.json을 참조한다."])
    (args.output/"RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
