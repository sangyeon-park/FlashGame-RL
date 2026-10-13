"""Real game rollout/update benchmarks, including sequential split-device costs."""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import gc
import hashlib
import json
import platform
import random
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from algorithms.pqn import PQNAgent, linear_schedule
from configs.schema import EnvConfig, PQNConfig, PPOConfig
from envs.walk_the_stork.env import VectorStorkEnv
from algorithms.ppo import PPOAgent
from envs.struggling.env import VectorStrugglingEnv
from training.trainers.on_policy import set_seed
from training.checkpoints import write_json


def synchronize(use_cuda):
    if use_cuda:
        torch.cuda.synchronize()


def processor_name():
    if platform.system() == "Windows":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor()


def write_markdown_report(directory):
    directory = Path(directory)
    data = json.loads((directory/"results.json").read_text(encoding="utf-8"))
    names = {"walk-the-stork":"황새오래걷기", "struggling":"고군분투"}
    rows = data["summary"]
    def case(game, algorithm, rollout, update):
        return next(r for r in rows if (r["game"],r["algorithm"],r["rollout_device"],r["update_device"]) == (game,algorithm,rollout,update))
    def ms(row, metric):
        return row[metric]["mean"]*1000
    lines = ["# CPU/CUDA rollout·update 측정", "",
        f"측정 장치: {data['hardware'].get('cpu_model', data['hardware']['cpu'])}, {data['hardware']['gpu']}. CPU intra-op/inter-op 각 1 thread.",
        f"PyTorch {data['hardware']['torch']}; CUDA {data['hardware']['cuda']}.", "",
        "현재 CLI 기본값과 같은 실제 게임 환경·학습 코드를 사용했다. Optimizer는 AdamW, lr=0.00025,",
        "weight decay=0, SIGReg 미사용, hidden=256. PQN epsilon은 1부터 0.001까지 2,400만 step 스케줄이다.", "",
        "| 알고리즘 | 환경 수 | rollout 스텝 | 배치 | minibatch 수 | update epochs | LayerNorm |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for algorithm in ("pqn","ppo"):
        config = next(r["config"] for r in data["runs"] if r["algorithm"]==algorithm)
        lines.append(f"| {algorithm.upper()} | {config['num_envs']} | {config['num_steps']} | {config['num_envs']*config['num_steps']} | {config['num_minibatches']} | {config['update_epochs']} | {config['layer_norm']} |")
    controls=data["controls"]
    lines += ["", f"각 조합은 seed 1·2·3으로 {controls['repeats']}회, 매회 워밍업 {controls['warmup']} iteration 뒤 {controls['iterations']} iteration을 측정했다.",
        "실행 순서를 반복마다 섞었으며 각 측정 경계에서 CUDA synchronize를 호출했다.",
        "같은 seed라도 CPU/CUDA RNG·수치 연산이 달라 궤적이 비트 단위로 같지는 않다.", "",
        "Rollout은 정책 추론·행동 선택·환경 전이·buffer 기록·episode/extrema 집계를 포함한다.",
        "Update는 return/GAE 계산과 optimizer 업데이트를 포함한다. 혼합 조합의 배치/가중치 전송은 별도로 측정한다.",
        "준비·무작위 baseline·평가·plasticity·TensorBoard·checkpoint 저장은 제외했다. 학습 성능이나 장기 수렴 비교가 아니다.", "",
        "## CPU와 CUDA를 전체에 사용하는 경우", "",
        "단위는 iteration당 ms, 평균 ± 반복 평균의 표준편차다(신뢰구간이 아님).", "",
        "| 게임 | 알고리즘 | CPU rollout | CUDA rollout | CPU update | CUDA update | CPU 전체 | CUDA 전체 | CPU 속도 배수 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def formatted(row,metric):
        value=row[metric]
        return f"{value['mean']*1000:.1f} ± {value['std_between_repeats']*1000:.1f}"
    for game in names:
        for algorithm in ("pqn","ppo"):
            cpu=case(game,algorithm,"cpu","cpu"); cuda=case(game,algorithm,"cuda","cuda")
            values=[formatted(r,m) for m in ("rollout_seconds","update_seconds","total_seconds") for r in (cpu,cuda)]
            lines.append(f"| {names[game]} | {algorithm.upper()} | " + " | ".join(values) + f" | {ms(cuda,'total_seconds')/ms(cpu,'total_seconds'):.2f}× |")
    lines += ["", "## 혼합 조합까지 포함한 전체 시간", "",
        "순서는 rollout→update 장치. 전체 시간에는 배치와 갱신된 가중치의 전송을 포함한다.",
        "혼합 조합은 벤치마크 내부의 순차 실행 구현이며 일반 학습 CLI는 단일 --device를 사용한다.", "",
        "| 게임 | 알고리즘 | CPU→CPU | CPU→CUDA | CUDA→CPU | CUDA→CUDA | 가장 빠른 조합 |",
        "|---|---|---:|---:|---:|---:|---|"]
    for game in names:
        for algorithm in ("pqn","ppo"):
            cases=[case(game,algorithm,r,u) for r,u in (("cpu","cpu"),("cpu","cuda"),("cuda","cpu"),("cuda","cuda"))]
            best=min(cases,key=lambda r:r["total_seconds"]["mean"])
            lines.append(f"| {names[game]} | {algorithm.upper()} | " + " | ".join(formatted(r,"total_seconds") for r in cases) + f" | {best['rollout_device'].upper()}→{best['update_device'].upper()} |")
    lines += ["", "## 재현", "", "```powershell",
        "Set-Location 'D:\\RL-walk-the-stork'",
        "& 'C:\\Users\\tkddu\\miniconda3\\envs\\walk-the-stork\\python.exe' -m tools.benchmark.benchmark_devices --iterations 20 --warmup 5 --repeats 3 --output measurements/device_benchmark_new",
        "```", "", "results.json에 각 iteration의 시간, loss, 설정, seed, 소스 해시를 보존했다.",
        "다른 배치 크기·optimizer·SIGReg 설정·장치에서의 속도는 별도 측정해야 한다."]
    path=directory/"REPORT.md"
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return path


def run_case(game, algorithm, rollout_device, update_device, seed, warmup, iterations):
    set_seed(seed)
    config = replace(PQNConfig() if algorithm == "pqn" else PPOConfig(), seed=seed)
    if algorithm == "pqn":
        config = replace(config, final_epsilon=.001)
    if game == "struggling":
        config = replace(config, observation_dim=167, action_dim=2)
    env_config = EnvConfig(**dict(json.loads((resource_path('RL/approved_env.json')).read_text()), game=game))
    cls = PQNAgent if algorithm == "pqn" else PPOAgent
    actor = cls(config, rollout_device)
    split = rollout_device != update_device
    learner = cls(config, update_device) if split else actor
    if split:
        learner.model.load_state_dict(actor.model.state_dict())
    env = (VectorStrugglingEnv if game == "struggling" else VectorStorkEnv)(config.num_envs, env_config, rollout_device)
    obs = env.reset()
    use_cuda = "cuda" in (rollout_device, update_device)
    synchronize(use_cuda)
    records = []
    global_step = 0
    max_q = 1.
    recent_clears = []
    episodes = 0
    for iteration in range(warmup + iterations):
        synchronize(use_cuda)
        start = time.perf_counter()
        completed = []
        max_training_q = torch.tensor(max_q, device=rollout_device, dtype=env.dtype)
        v_min, v_max = env.state[:, 1].min(), env.state[:, 1].max()
        for step in range(config.num_steps):
            global_step += config.num_envs
            epsilon = linear_schedule(config.start_epsilon, config.final_epsilon,
                config.exploration_fraction*24000000, global_step) if algorithm == "pqn" else None
            actions = actor.act(step, obs, epsilon) if algorithm == "pqn" else actor.act(step, obs)
            outcome = env.step(actions)
            actor.record_outcomes(step, outcome.rewards, outcome.terminated, outcome.truncated, outcome.final_obs)
            obs = outcome.obs
            max_training_q = torch.maximum(max_training_q, outcome.episode_q.max())
            v_min = torch.minimum(v_min, outcome.velocity.min())
            v_max = torch.maximum(v_max, outcome.velocity.max())
            done = outcome.terminated | outcome.truncated
            completed.append(torch.stack((done, outcome.episode_success), dim=1) if game == "struggling" else done)
        # Include production per-rollout completion/extrema accounting, before update
        # rather than afterwards so the measured update contains only learner work.
        max_q, _, _ = torch.stack((max_training_q, v_min, v_max)).cpu().tolist()
        batch = torch.stack(completed).cpu().numpy()
        if game == "struggling":
            clears = batch[..., 1][batch[..., 0].astype(bool)]
            episodes += len(clears)
            recent_clears = (recent_clears + clears.astype(bool).tolist())[-50:]
        else:
            episodes += int(batch.sum())
        synchronize(use_cuda)
        rollout_end = time.perf_counter()
        next_obs = obs
        if split:
            for name, buffer in vars(actor).items():
                if name.endswith("_buf") and isinstance(buffer, torch.Tensor):
                    getattr(learner, name).copy_(buffer)
            next_obs = obs.to(update_device)
            synchronize(use_cuda)
        transfer_end = time.perf_counter()
        targets = learner.compute_returns(next_obs)
        synchronize(use_cuda)
        returns_end = time.perf_counter()
        loss, _ = learner.learn(targets)
        if not np.isfinite(loss):
            raise ValueError(f"Nonfinite {game} {algorithm} loss")
        if algorithm == "ppo" and learner.last_learning_metrics["ppo_optimizer_steps"] != config.num_minibatches*config.update_epochs:
            raise AssertionError("Benchmark requires every configured optimizer step")
        synchronize(use_cuda)
        update_end = time.perf_counter()
        if split:
            actor.model.load_state_dict(learner.model.state_dict())
            synchronize(use_cuda)
        end = time.perf_counter()
        if iteration >= warmup:
            records.append(dict(iteration=iteration-warmup+1, rollout_seconds=rollout_end-start,
                batch_transfer_seconds=transfer_end-rollout_end, returns_seconds=returns_end-transfer_end,
                optimizer_seconds=update_end-returns_end, update_seconds=update_end-transfer_end,
                weights_transfer_seconds=end-update_end, total_seconds=end-start, loss=loss))
    result = dict(game=game, algorithm=algorithm, rollout_device=rollout_device,
        update_device=update_device, seed=seed, warmup_iterations=warmup,
        measured_iterations=iterations, measured_transitions=config.batch_size*iterations,
        config=config.to_dict(), env_config=env_config.to_dict(), episodes=episodes, records=records)
    del actor, learner, env
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("iterations/repeats must be positive and warmup nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("CPU/CUDA comparison needs an available CUDA device")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    properties = torch.cuda.get_device_properties(0)
    report = dict(started_at=datetime.now().astimezone().isoformat(),
        scope="real model environments and actual optimizer updates, excludes setup, baseline, evaluation, plasticity, TensorBoard and checkpoints; sequential split-device prototype",
        hardware=dict(cpu=platform.processor(), cpu_model=processor_name(), gpu=properties.name,
            gpu_memory_bytes=properties.total_memory, torch=torch.__version__, cuda=torch.version.cuda,
            intraop_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads()),
        controls=dict(configurations={"pqn":replace(PQNConfig(), final_epsilon=.001).to_dict(), "ppo":PPOConfig().to_dict()},
            optimizer="adamw", learning_rate=.00025,
            sigreg_lambda=0, seed_per_repeat=[1+i for i in range(args.repeats)],
            cuda_synchronization="each timed phase boundary", warmup=args.warmup,
            iterations=args.iterations, repeats=args.repeats), runs=[])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/"progress.json", report)
    combinations = [(g, a, r, u) for g in ("walk-the-stork", "struggling")
        for a in ("pqn", "ppo") for r in ("cpu", "cuda") for u in ("cpu", "cuda")]
    for repeat in range(args.repeats):
        order = combinations.copy()
        random.Random(20261004+repeat).shuffle(order)
        for game, algorithm, rollout, update in order:
            result = run_case(game, algorithm, rollout, update, 1+repeat, args.warmup, args.iterations)
            result["repeat"] = repeat+1
            report["runs"].append(result)
            rows = result["records"]
            print(json.dumps(dict(repeat=repeat+1, game=game, algorithm=algorithm,
                rollout=rollout, update=update, rollout_ms=1000*np.mean([r["rollout_seconds"] for r in rows]),
                update_ms=1000*np.mean([r["update_seconds"] for r in rows]),
                total_ms=1000*np.mean([r["total_seconds"] for r in rows]))), flush=True)
            write_json(args.output/"progress.json", report)
    report["summary"] = []
    for game, algorithm, rollout, update in combinations:
        runs = [r for r in report["runs"] if (r["game"],r["algorithm"],r["rollout_device"],r["update_device"]) == (game,algorithm,rollout,update)]
        row = dict(game=game, algorithm=algorithm, rollout_device=rollout, update_device=update)
        for metric in ("rollout_seconds", "returns_seconds", "optimizer_seconds", "update_seconds",
                       "batch_transfer_seconds", "weights_transfer_seconds", "total_seconds"):
            means = [float(np.mean([i[metric] for i in r["records"]])) for r in runs]
            row[metric] = dict(mean=float(np.mean(means)), std_between_repeats=float(np.std(means,ddof=1)) if len(means)>1 else 0., per_repeat=means)
        row["batch_size"] = runs[0]["config"]["num_envs"]*runs[0]["config"]["num_steps"]
        row["timesteps_per_second"] = row["batch_size"]/row["total_seconds"]["mean"]
        report["summary"].append(row)
    report["completed_at"] = datetime.now().astimezone().isoformat()
    report["source_sha256"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    write_json(args.output/"results.json", report)
    write_markdown_report(args.output)
    print(f"Completed: {(args.output/'results.json').resolve()}", flush=True)


if __name__ == "__main__":
    main()
