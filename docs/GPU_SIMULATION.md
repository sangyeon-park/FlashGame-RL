# GPU 시뮬레이션

피카츄 배구는 선택형 `backend="cuda"`를 지원한다. 기본 backend는 기존 `node`다.
CUDA에서 세계 상태·물리·관측·보상·종료·동일 step 자동 reset과 PPO rollout
buffer를 유지한다. 물리 계산은 한 스레드가 한 세계를 담당하는 CUDA 커널로 묶었다.
환경 step에서 행동·관측·보상을 CPU로 가져오지 않는다.

성능·검증 결과는 [2026-10-23 측정 보고서](comparisons/gpu_simulation_20261023.md)를 참고한다.
외다리 걷기는 기존 Torch CUDA 구현을 측정했으며 물리 구현을 교체하지 않았다.

## 사용

```python
import torch
import flashgame_rl

env = flashgame_rl.make_tensor_env(
    "pikachu-volleyball", num_envs=1024, device="cuda",
    backend="cuda", opponent="current_selfplay", seed=1,
)
try:
    obs = env.reset(seed=1)   # CUDA float32 [1024, 36]
    actions = torch.zeros(1024, dtype=torch.long, device="cuda")
    result = env.step(actions)
    # result.obs/rewards/terminated/final_obs 모두 CUDA tensor.
finally:
    env.close()
```

`current_selfplay`에서 `num_envs`는 학습자 stream 수다. 두 stream이 한 세계의
왼쪽·오른쪽을 제어한다. 1024 stream은 512 세계이고, 32 step rollout은 32,768개
학습 전이다. `builtin`/`random`/`league`에서는 stream당 한 세계를 사용한다.

기존 학습 CLI에는 새 환경 설정 파일을 전달한다. 다음은 실행 예시이며 이번 구현
작업에서 장기 학습을 시작한 명령이 아니다.

```powershell
flashgame-rl train --game pikachu-volleyball --algorithm ppo --env-config configs/games/pikachu_volleyball_cuda_selfplay_env.json --device cuda --num-envs 1024 --num-steps 32 --num-minibatches 32 --update-epochs 2 --hidden-size 256 --total-timesteps 24000000
```

환경 수 변경은 PPO batch/minibatch 크기도 바꾼다. 속도 결과로 기존 실험의 환경 수나
하이퍼파라미터를 자동 변경하지 않는다. 정책 성능은 별도 예산·seed 비교가 필요하다.

## 지원 범위와 RNG

- 학습 상대: `current_selfplay`, `random`, 원본 `builtin`, 과거 정책 `league`.
- DuckLL은 `backend="cuda", opponent="duckll13", duckll_sampling="cuda_mastery"`의
  고정 왼쪽 또는 오른쪽의 단계별 학습을 지원한다. 한 환경에서 양 코트 동시 학습, match 단위 학습, 프레임 벌점은
  이 경로에서 거부한다. 상세 설정과 검증은 [GPU DuckLL 실험](comparisons/pikachu_cuda_duckll_mastery_20261023.md)을 참조한다.
- `envs.pikachu_volleyball.evaluate_cuda.evaluate_cuda`는 지정한 고정 코트의 15점 경기를 GPU에서 평가한다.
  최신실험의10iteration주기/양선공2경기승급은 [GPU 평가 변경 기록](comparisons/pikachu_cuda_pairs_20261023.md)에 있다.
- 기본 평가 API는 CUDA 학습 모델도 기존 Node 원본 JS 또는 pinned DuckLL로 평가한다.
  새 단계별 실험은 별도의 `evaluate_cuda`를 지정해 정기·최종 평가도 GPU에서 수행한다.
- 독립된 두 코트 모델의 현재 정책끼리 학습하는 파이프라인은
  `experiments.pikachu.cuda_court_selfplay`에 있다. 물리 세계 수와 두 모델의 학습 전이 수를
  구분한다. 26판 screening 전승 후 같은 가중치로 260판을 진행하며, 실패하면 self-play만
  계속한다. [실험 설정](comparisons/pikachu_cuda_fresh_selfplay_20261024.md),
  [반복 감지](comparisons/pikachu_cuda_selfplay_repetition_20261024.md),
  [랠리 10분 제한](comparisons/pikachu_cuda_selfplay_10min_eval_20261024.md)을 참조한다.
- CUDA backend는 CUDA device가 필요하다. CPU로 자동 전환하지 않는다. 텐서 API 또는
  `make_vector(..., device="cuda")`를 사용한다. NumPy/Gymnasium vector API는 반환 시
  CPU 복사를 하므로 GPU 내 수집에는 `make_tensor_env`를 사용한다.
- 세계별 물리 RNG는 원본 wrapper와 동일한 xorshift32 및 `rand()` 변환을 사용한다.
  reset·상대 선택은 GPU의 로컬 generator/세계별 reset RNG를 사용하므로, 같은 최상위
  seed라도 Node와 동일한 전체 궤적을 약속하지 않는다. 동일한 물리 상태·세계 seed·행동을
  공급한 전이 대조와, 각 backend 내부의 재현성 검사를 구별한다.
- `league`는 선택한 과거 정책을 rally가 끝날 때까지 유지한다. pool에서 밀려난 정책도
  사용 중이면 보존하며, snapshot 갱신 경계에서만 정리한다. 상대 추론/행동 샘플링은 GPU에서
  한다. snapshot 경계에는 활성 정책 ID를 CPU에서 확인한다.
- 기본 자동 reset 경로는 프레임마다 CPU 동기화하지 않는다. `autoreset=False`는 종료 후
  잘못된 재호출을 즉시 거부하기 위해 종료 flag를 CPU에서 확인한다.

## 런타임과 검증

CUDA-enabled PyTorch와 NVRTC가 필요하다. 현재 Windows PyTorch 2.7.1+cu126에
동봉된 NVRTC를 사용해 확인했다. 별도의 nvcc/Triton/CuPy 설치 없이 최초 생성 시
CUDA source를 PTX로 컴파일하고, CUDA Driver API로 PyTorch의 현재 stream에 실행한다.
텐서 메모리는 PyTorch가 소유하며, 다른 stream에서도 allocator 수명을 기록한다.
Linux 라이브러리 탐색 경로도 있지만 이번 실행 검증은 Windows/GTX 1660 SUPER에서 수행했다.

물리는 원본의 정수 위치·속도와 프레임 순서, 비대칭 벽, 내장 AI의 착지 예측을 유지한다.
오디오/그리기와 rally 종료 후의 승리 애니메이션은 학습 세계의 상태에 포함하지 않는다.
원본 JS의 commit/hash는 `games/pikachu_volleyball/assets/provenance.json`에 있으며,
CUDA 이식 파일은 `games/pikachu_volleyball/physics.cu`다. 원본 다운로드 파일은 수정하지 않았다.

PPO의 GAE·gradient update는 GPU에서 계산한다. explained variance도 GPU에서 축약한
통계만 CPU로 보낸다. minibatch index 및 학습 실행 제어는 Python/CPU가 담당할 수 있다.
episode 로그는 rollout 경계에 모아서 CPU로 가져오며, 체크포인트와 원본 평가도 CPU 작업을
포함한다. 따라서 전체 프로그램의 CPU 사용량이 0이 된다는 의미는 아니다.

```powershell
python -m unittest tests.test_pikachu_cuda -v
python -m tools.benchmark.gpu_simulation --game walk-the-stork --counts 128 1024 --repeats 3 --updates 4 --output measurements/stork_gpu_new
python -m tools.benchmark.gpu_simulation --game pikachu-volleyball --counts 128 1024 --repeats 3 --updates 4 --output measurements/pikachu_gpu_new
```

대조 검사는 유한 상태·행동열의 증거이며 모든 가능한 상태의 동치 증명은 아니다.
CUDA 행동 범위 검사는 비동기 device assertion을 사용하므로 잘못된 행동의 오류는 다음
CUDA 동기화에서 나타날 수 있다. 유효 행동은 정수 0–17이다.
