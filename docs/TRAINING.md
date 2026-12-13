# 직접 학습 실행 및 상태 확인

PowerShell에서 프로젝트의 기존 Conda 환경을 활성화한다.

```powershell
conda activate walk-the-stork
Set-Location <repo>
```

다음은 QWOP `run` task의 PQN 학습 명령이다. 최근 실험의 hidden size 512와
learning rate 0.0001을 유지하고, gamma만 0.99로 지정한 **새 실험** 예시다.
아래 명령을 직접 실행해야 학습이 시작된다.

```powershell
python -u -m training.train --game qwop --task run --algorithm pqn --model mlp `
  --total-timesteps 30000000 --seed 1 --device cpu `
  --hidden-size 512 --learning-rate 0.0001 --gamma 0.99 --layer-norm `
  --num-envs 128 --num-steps 32 --num-minibatches 32 --update-epochs 2 `
  --qwop-backend chrome --qwop-workers 6 --qwop-worker-mode process `
  --eval-interval 100 --baseline-episodes 100 --progress-interval 10
```

결과는 새 `runs/qwop/pqn_<timestamp>/`에 저장된다. 시작 시 절대 경로가
출력된다. 기존 완료 실험과 체크포인트는 입력으로 사용하지 않는다.
4096개 전이 단위로 업데이트하므로 실제 예산은 29,999,104 step이다.
`--eval-interval 100`은 **rollout 100회**, 즉 409,600 step마다 평가한다는 뜻이다.
QWOP repeat1에서는 step 하나가 물리 프레임 하나다.

QWOP은 한 게임에 두 version이 있다. 위 명령은 기본 version `html`(원본 HTML5)이다.
원본 Flash version은 `--version flash`로 고르며, 결과는 `runs/qwop/flash/` 아래에 저장된다.

```powershell
python -u -m training.train --game qwop --version flash --algorithm ppo --total-timesteps 29999104
```

설정·보상·검증 범위는 [QWOP flash 환경 문서](mdp/qwop_flash.md)에 있다.

직전 완료 실험의 설정을 다시 쓰려면 위 명령의 세 값을
`--hidden-size 256 --learning-rate 0.00025 --gamma 0.99`로 변경한다.
gamma 0.999를 재실험하려면 `--gamma 0.999`로 명시한다.

## 학습 화면

무작위 baseline 평가를 끝내고 환경을 닫은 뒤 학습 환경을 만든다.
이 단계도 콘솔에 표시된다. 이후 다음 내용을 기본 10초마다 출력한다.
출력 시점은 rollout/보고 경계이며, 오래 걸리는 작업 중에는 그 작업이 끝난
뒤 출력한다. 평가는 끝나는 즉시 출력한다. 일반 터미널에서는 하나의 상태 화면을
제자리에서 갱신한다. 로그 파일로 리다이렉트하면 각 시점의 기록을 누적한다.

- 진행률, 처리한 step / 전체 step, 경과 시간, 예상 남은 시간, 처리 속도
- `Latest eval`: 가장 최근 평가의 step, 보상 합, 거리, 프레임당 보상,
  완주 관측 비율, 종료 이유
- `Best model`: 저장된 최고 모델의 평가 결과 및 해당 step
- 훈련 에피소드에서 관측된 완주 수 / 종료된 에피소드 수
- 최고 모델 갱신 시 `best.pt`의 절대 경로

훈련 완주 수는 탐험 행동을 포함한 학습용 환경의 누적 집계다. QWOP의 clean
landing은 게임의 정상 착지 성공 조건으로 종료됐다는 뜻이다. 분모는 지금까지
종료된 훈련 에피소드이며, 진행 중인 에피소드는 포함하지 않는다.
`Latest eval`의 greedy 평가 결과와 별개의 수치다.

남은 시간은 지금까지의 평균 처리 속도를 기반으로 한 추정이다.
QWOP `run`의 best 기준은 평가 에피소드들의 평균 **비할인 보상 합**이다.
거리나 완주 속도가 best 선정 기준은 아니므로 거리·프레임당 보상·완주 여부를
함께 확인해야 한다. 기본 평가는 동일 평가 seed의 greedy 에피소드 1회이며,
그 결과를 일반적인 성공 확률로 해석하지 않는다.
완주 시간은 게임의 nominal 30Hz를 기준으로 한다.

`--progress-interval 5`로 출력 간격을 변경하고 `--no-progress`로 상태 보고를
끄더라도 학습 계산과 설정은 같다. 시작 시 모델 구조와 설정은 계속 출력한다.
`status.json`에는 최근 평가 `latest_eval`과 최고 평가 `best_eval`이 함께 저장된다.

TensorBoard는 다른 PowerShell 창에서 실행한다.

```powershell
conda activate walk-the-stork
Set-Location <repo>
python -m tensorboard.main --logdir runs/qwop --port 6006
```

브라우저에서 <http://localhost:6006>을 연다. 학습/평가 보상, 거리, 완주,
effective rank, dormant neuron 등의 시간별 변화를 확인할 수 있다.
`Ctrl+C`로 학습을 중지하면 PPO/PQN은 `interrupted.pt` 저장을 시도하고 환경을
닫는다. 강제 프로세스 종료는 이 저장 절차를 실행하지 않는다.

## HumanoidBench에서 사용하는 gamma

2026-10-13 확인. 공식 저장소 commit
`cb1189039151c8aadaaa987b442da54383c87fab`의 학습 코드/기본 설정 기준이다.
특정 실행이 명령행에서 값을 덮어썼는지는 개별 실행 설정으로 확인해야 한다.

| 알고리즘 | 기본 gamma | 근거 |
|---|---:|---|
| PPO (SB3) | 0.99 | 공식 실행 스크립트는 gamma를 넘기지 않으며, 설치 대상으로 명시된 SB3 2.3.2의 PPO 기본값이 0.99 |
| SAC | 0.99 | `get_default_config()`의 `discount: 0.99` |
| DreamerV3 | 약 0.996997 | `horizon: 333`, 실제 계산 `discount = 1 - 1 / horizon`; HumanoidBench preset에서 이를 덮어쓰지 않음 |
| TD-MPC2 | 에피소드 길이에 따라 0.95~0.995 | `clip(1 - 5 / episode_length, 0.95, 0.995)`; 예를 들어 길이 1000이면 0.995 |

공식 출처:

- [HumanoidBench 실행 및 버전 안내](https://github.com/carlosferrazza/humanoid-bench/blob/cb1189039151c8aadaaa987b442da54383c87fab/README.md)
- [PPO 실행](https://github.com/carlosferrazza/humanoid-bench/blob/cb1189039151c8aadaaa987b442da54383c87fab/ppo/run_sb3_ppo.py), [SB3 2.3.2 PPO 기본값](https://github.com/DLR-RM/stable-baselines3/blob/v2.3.2/stable_baselines3/ppo/ppo.py)
- [SAC 설정](https://github.com/carlosferrazza/humanoid-bench/blob/cb1189039151c8aadaaa987b442da54383c87fab/jaxrl_m/examples/mujoco/sac.py)
- [DreamerV3 설정](https://github.com/carlosferrazza/humanoid-bench/blob/cb1189039151c8aadaaa987b442da54383c87fab/dreamerv3/embodied/agents/dreamerv3/configs.yaml), [discount 계산](https://github.com/carlosferrazza/humanoid-bench/blob/cb1189039151c8aadaaa987b442da54383c87fab/dreamerv3/embodied/agents/dreamerv3/agent.py)
- [TD-MPC2 설정](https://github.com/carlosferrazza/humanoid-bench/blob/cb1189039151c8aadaaa987b442da54383c87fab/tdmpc2/tdmpc2/config.yaml), [discount 계산](https://github.com/carlosferrazza/humanoid-bench/blob/cb1189039151c8aadaaa987b442da54383c87fab/tdmpc2/tdmpc2/tdmpc2.py)

benchmark 공통의 단일 값은 없다. PQN의 비교 기준으로는 기존 PQN 기본값,
직전 완료 실험, PPO/SAC 설정과 일치하는 0.99를 권장한다.
다만 다른 알고리즘의 값만으로 QWOP의 최적값이 결정되지는 않는다.
gamma는 환경 step마다 적용되는 계수다. step의 실제 시간 간격이 다르면 같은
숫자라도 할인하는 시간 범위가 다르다. QWOP repeat1/30Hz에서
`1/(1-gamma)`를 시간 범위의 대략적인 척도로 사용하면 0.99는 약 3.33초,
0.999는 약 33.33초다.


## QWOP의 두 가지 최고 모델

- `best.pt`: task의 기존 선정 기준. 기본 `run`에서는 평가 평균 리턴 최대.
- `best_fast.pt`: 평가 에피소드가 모두 정상 착지까지 성공한 모델 중 평균 완주 시간이 최소인 모델. 실패·timeout·단순 100m 통과는 제외하며, 시간은 종료 프레임 / 30Hz다. 동점은 기존 모델을 유지한다. 성공 모델이 없으면 파일을 만들지 않는다.
- `best_fast.json`: 선정 기준, 완주 시간, 평가 결과와 학습 step. 보상과 학습 loss는 바꾸지 않는다.

PPO/PQN/SAC/FlashSAC/FastTD3의 새 학습은 평가 시 두 기준을 독립적으로 저장한다. 실행 중인 이전 버전 PQN에는 `experiments.qwop.html.after_training` 감시 프로그램을 붙여 남아 있는 `best.pt`, 이후의 `latest.pt`와 최종 checkpoint에서 추가 저장할 수 있다. 이미 덮어쓴 과거 모델은 복구할 수 없다. 이 감시 프로그램은 manifest에 지정된 PQN이 정상 완료하고 프로세스가 종료된 후에만 지정된 PPO 명령을 한 번 실행하며, 실패나 중단 시 PPO를 시작하지 않는다.
