# Walk-the-Stork / 고군분투 / QWOP PQN · PPO

QWOP도 `--game qwop`로 학습한다. 원본 float64 Box2D를 설치된 Chrome의 V8에서 렌더링 없이 실행하며,
새 QWOP 보상은 유한 완주 시간 보상에 `Phi=clip(거리/100,0,1)`의 차이를 더한다.
매 프레임 `-1/7500`, 정상 착지 `+1`, 실패/시간초과에는 남은 시간 비용을 적용한다.
모든 종료 상태의 Phi는 0이며 시간초과 bootstrap도 0이다. 이 설정은 `gamma=1`이 필요하다.
288차원 내부 상태 관측과 16가지 QWOP 키 조합을 사용한다.
정확한 simulator MDP와 compact 관측의 Markov성 한계, 물리/시간 단위, 보상과 종료,
다운로드·학습·검증 명령은 [QWOP_MDP.md](QWOP_MDP.md)에 정리했다.
기본 `chrome` backend는 원본 게임과 같은 런타임의 Math를 쓰고 binary batch를 전달한다.
Playwright와 Chrome가 필요하다. `embedded`와 `node`는 과거 실험/비교용 backend다.
기존 MiniRacer는 삼각함수의 하위 비트가 달라 장기 궤적이 원본과 어긋난다.

```powershell
python -m RL.train --game qwop --algorithm pqn --total-timesteps 24000000 --num-envs 16 --num-steps 32 --num-minibatches 8 --update-epochs 2 --seed 1 --device cpu
python -m RL.train --game qwop --algorithm ppo --total-timesteps 24000000 --num-envs 16 --num-steps 32 --num-minibatches 8 --update-epochs 2 --seed 1 --device cpu
```

렌더링 없이 원본 SWF의 프레임 전이식을 실행하는 병렬 환경과 PQN/PPO 학습 코드다.
이 폴더의 학습·평가 결과는 **수식 모델에서의 결과**이며, 실제 SWF/Ruffle 플레이 기록이 아니다.

## 게임별 결과 폴더와 TensorBoard

CPU/CUDA의 rollout·update 속도 비교는 다음 명령으로 재현한다.
현재 PQN/PPO 기본 설정으로 두 게임의 CPU→CPU, CPU→CUDA, CUDA→CPU,
CUDA→CUDA 조합을 실제로 학습하며 각 단계와 전송 시간을 따로 측정한다.
혼합 조합은 벤치마크 내부 구현이며 일반 학습 CLI는 단일 `--device`를 사용한다.
워밍업·초기 준비·baseline·평가·plasticity·TensorBoard·체크포인트 쓰기는 측정에서 제외한다.
결과와 개별 iteration 시간은 JSON으로 저장한다.

```powershell
python -m RL.benchmark_devices --warmup 5 --iterations 20 --repeats 3 --output measurements/device_benchmark_new
```

`--output`을 생략하면 게임과 알고리즘에 따라 자동으로 run 폴더를 만든다.

```text
RL/results/
  walk-the-stork/pqn_시각/tensorboard/
  walk-the-stork/ppo_시각/tensorboard/
  struggling/pqn_시각/tensorboard/
  struggling/ppo_시각/tensorboard/
```

체크포인트와 설정 파일도 같은 run 폴더에 저장한다. 학습 로그는 TensorBoard만 기록한다. 게임 이름은 상위 폴더에 있으므로
run 이름에 `struggling_`을 반복해서 붙이지 않는다. 기존 10개 run도 이 구조로 옮겼다.

```powershell
python -m RL.train --game struggling --algorithm pqn --total-timesteps 24000000
python -m RL.train --game walk-the-stork --algorithm ppo --total-timesteps 24000000

# 고군분투 run만 확인
python -m tensorboard.main --logdir RL/results/struggling --port 6006

# 황새오래걷기 run만 확인
python -m tensorboard.main --logdir RL/results/walk-the-stork --port 6006

# 두 게임을 함께 확인: run 이름에 상위 게임 폴더가 표시된다
python -m tensorboard.main --logdir RL/results --port 6006
```

`--output`으로 직접 지정할 때는 `RL/results/struggling/pqn_실험이름`처럼 쓴다.
기존처럼 `RL/results/struggling_pqn_실험이름`을 지정해도 게임 폴더로 정리한다.
외부 사용자 지정 경로는 그대로 사용한다. `--resume`과 함께 `--output`을 생략하면
해당 체크포인트의 run 폴더를 계속 사용한다.

## 게임 선택과 고군분투 일반 모드

기본값은 `--game walk-the-stork`이며 `--game struggling`으로 고군분투를 선택한다.
`struggling.py`는 원본 SWF의 `SetGame`과 `MapData`에서 추출한 일반 모드 전이식이다.
한 step은 입력 이벤트 → 지형 스크롤/생성 → 캐릭터 → 로프 순서의 논리적 1프레임이다.

- 관측 167차원: 높이/속도/로프 좌표/회전/진행량, status와 실제 콜백 종류,
  이전 외부 버튼과 내부 click, 포즈, 활성 블록 6개, 선택된 맵 큐 전체(27칸).
  연속값은 각각의 물리적 스케일로 정규화하며 범위를 clip하지 않는다.
- 행동 0/1 = 버튼 뗌/누름. 이전 버튼과 달라질 때만 up/down 이벤트를 발생시킨다.
  클릭 이벤트를 매 프레임 반복하는 환경과 다르다.
- 시작점과 일반 모드 속도 15를 유지한다. 숨겨진 2배속 모드는 포함하지 않는다.
- 생존 +0.01, 사망 -1. `goFinish` 엔딩 진입을 성공 종료로 기록하며,
  해당 프레임도 +0.01이고 별도의 클리어 보너스는 없다.
- 맵 큐를 관측하므로 내부 상태 MDP다. 큐를 숨긴 화면 관측은 별도 POMDP다.
  맵 추첨 분포는 원본과 같지만 독립 RNG를 사용하므로 Ruffle의 동일 seed 재생은 아니다.
- greedy 평가는 독립 seed 10001로 16개 시작 에피소드를 실행한다.
  `clear_rate`를 기록한다. 최적 체크포인트는 클리어율, 생성한 블록 수 순으로 선택한다.
  고군분투에는 `distance_m`을 기록하지 않는다.

```powershell
python -m RL.train_pqn --game struggling --algorithm pqn --total-timesteps 24000000 --output ("RL/results/struggling/pqn_" + (Get-Date -Format 'yyyyMMdd_HHmmss')) --num-envs 128 --num-steps 32 --num-minibatches 32 --update-epochs 2 --learning-rate 0.00025 --final-epsilon 0.001 --seed 1 --device cpu
python -m RL.train_pqn --game struggling --algorithm ppo --total-timesteps 24000000 --output ("RL/results/struggling/ppo_" + (Get-Date -Format 'yyyyMMdd_HHmmss')) --num-envs 128 --num-steps 32 --num-minibatches 32 --update-epochs 2 --learning-rate 0.00025 --seed 1 --device cpu
python -m RL.evaluate_checkpoint <checkpoint.pt> --output <evaluation.json>
python -m unittest RL.test_struggling -q
python -m RL.verify_struggling
```

4,096스텝 rollout을 완성한 뒤 종료하므로 요청 24,000,000에 대해 실제 23,998,464스텝이다.
요청/실제 스텝 수, 환경 설정, SWF 해시, 모든 Python 소스 해시는 실행 폴더에 기록된다.
원본-start Ruffle 134프레임 검증 로그는 `measurements/struggling_probe`에 보존되어 있다.
이 검증은 점프/로프/회전/착지/사망을 포함하는 한 패턴의 검증이며 전체 맵과 엔딩의
동등성 증명은 아니다. 원본 추출과 MDP 근거는
`measurements/gogunbuntu_analysis/20261004/MDP_DESIGN.md`를 참조한다.
현재 구현의 정확한 관측 인덱스, 콜백/입력 전이, 보상과 종료의 정의는
`RL/STRUGGLING_MDP.md`에 정리했다.
`play_game.py`의 실제 엔진 온라인 실행은 현재 황새 체크포인트만 지원한다.
전체 레벨 증가와 엔딩 진입 프레임은 평지 고정 Ruffle 6,938프레임의 지형 상태로
별도 검증했다(`measurements/struggling_probe_flat/terrain_verification.json`).
이 평지 검증은 캐릭터 입력/운동을 검증 범위에서 제외하며 학습 지형은 원본 분포를 사용한다.
훈련 중 체크포인트 선택에 사용하지 않은 맵 seed로 재평가할 수 있다.

```powershell
python -m RL.evaluate_checkpoint <checkpoint.pt> --eval-episodes 256 --eval-seed 20001 --output <heldout.json>
```

Windows에서 상태 파일을 읽는 작업과 atomic 교체가 충돌하면 JSON 저장을 재시도한다.
오류로 멈춘 실행은 원래 명령의 같은 output에 `--resume <output>/interrupted.pt`를 추가해
이어서 실행할 수 있다. 모델·optimizer·누적 스텝과 기존 TensorBoard 이벤트를 유지하고 원래 전체 스텝의
epsilon/lr 스케줄을 이어간다. 기존 체크포인트는 환경/난수 상태를 저장하지 않았으므로
진행 중 에피소드와 RNG는 재시작한다. 변경 이력과 이 한계는 config.json에 기록한다.

2026-10-04 일반 모드의 두 요청 실행은 각각 23,998,464스텝을 완료했다.
별도 seed=30001의 256회 평가에서 PQN best는 136회 엔딩 진입(53.1%), 평균 생존
6,467.6프레임이었다. PPO best는 엔딩 진입 0회, 평균 생존 5,138.4프레임이었다.
전체 결과·초기 모델과 final 비교·원시 평가 데이터는
`measurements/struggling_training_20261004/RESULTS.md`와 같은 폴더의 JSON에 있다.

## 참고 코드

- 저장소: https://github.com/sangyeon-park/Danmaku-RL
- 고정 commit: `84436ccce61be211cbc364fc1d7e4cd61c5acfb3`
- 내려받은 원문은 `reference/`에 보존했다. 이 파일들은 직접 실행하지 않는다.
- `model.py`: 참고 MLP의 두 은닉층과 초기화 방식을 유지했다.
- `agent.py`: 참고 PQNAgent의 epsilon-greedy rollout, Q(lambda), 종료/시간제한
  bootstrap, minibatch shuffle, rollout 반복 학습을 유지했다.
  현재 기본 optimizer는 AdamW이며, 기존 Adam도 선택할 수 있다.
- `train_pqn.py`: 참고 학습/평가/체크포인트 구조를 황새의 배치 환경에 맞췄다.
- replay buffer와 별도의 target network는 사용하지 않는다.
- PPO 기준 소스는 CleanRL `cleanrl/ppo.py`, commit
  `e421c2e50b81febf639fced51a69e2602593d50d`다. 원문과 MIT license는
  `reference/cleanrl_ppo.py`, `reference/CLEANRL_LICENSE`에 보존했다.

## 사용자와 정한 설정

- 상태 순서: `(b, v, q)`. q는 현재 저장된 bi이며, 행동 전에 0.002를 더한다.
- 신경망 입력: `((b+180)/360, v/100, q/100)`.
  v는 음수일 수 있고 v/q가 100을 넘으면 입력이 1을 넘을 수 있다. clip하지 않는다.
  2026-10-03부터 새 학습은 `divide_100`을 사용한다. 기존 `divide_2000` 체크포인트의
  재평가는 저장된 환경 설정을 읽어 학습 당시의 2000 스케일을 유지한다.
- 실제 물리 계산 float64, 신경망 float32.
- 행동 0/1/2 = 왼쪽/무입력/오른쪽. 환경 step 하나 = 원본 물리 업데이트 하나.
- 원래 시작 상태 `(0,1,1)`. 임의 상태 주입, curriculum, action mask는 없다.
- 생존 보상 +0.01, 낙하 보상 -1. 낙하는 적분 전의 각도로 검사한다.
- 학습 에피소드는 원래 규칙에 따라 낙하할 때 종료한다.
- greedy 평가는 같은 시작점에서 한 에피소드만 진행한다.
- PQN 모델: `3 -> Linear(256) -> LayerNorm -> ReLU -> Linear(256) -> LayerNorm -> ReLU -> Linear(3)`.

## 유지한 PQN 기본값

**PQN** optimizer의 기본값은 **AdamW**다. `--optimizer adamw` 또는 옵션 생략 시
AdamW, `--optimizer adam`으로 기존 Adam을 사용할 수 있다. `--optimizer kron`으로
[Stable Gradients for Stable Learning at Scale in Deep Reinforcement Learning](https://arxiv.org/abs/2506.15544)의
[공식 구현](https://github.com/roger-creus/stable-deep-rl-at-scale/blob/5018636839caaf94be46c52e1e7f0ae2916d480a/src/utils/utils.py)과
같은 `kron_torch.Kron`(PSGD Kron)을 선택할 수 있다. 모델 구조와 PQN target,
minibatch, gradient clipping은 그대로 사용한다. Kron의 나머지 설정은
`kron-torch==0.3.3` 기본값이다(모멘텀 `b1=0.9`, weight decay는 사용자 인자,
preconditioner lr 0.1, update 확률 500 optimizer steps까지 1.0에서 이후 0.03으로 감소).

Windows에서는 Triton 없이 실행하도록 Kron의 `torch.compile` kernel wrapper를
벗긴 원본 함수들을 별도 namespace에 연결해 `step()`에서 직접 호출한다.
업데이트 확률 scheduler도 원래 수식의 eager 함수를 사용하고, 체크포인트를
불러온 후에도 이를 적용한다. 패키지 소스나 전역 모델의 컴파일 설정을 변경하지
않는다. optimizer 이름·버전·실행 경로·실제 learning rate는
실행 metadata와 체크포인트에 남으며 TensorBoard의 기존 `train/learning_rate`에도
실제 설정값이 기록된다.

2026-10-03 수정 전의 step별 `torch.compiler.set_stance("force_eager")` 방식은
Python 3.10.21 / PyTorch 2.7.1+cu126에서 반복 호출할 때 `None`의 reference count를
호출당 3씩 감소시켰다. 장시간 실행 후 `Fatal Python error: none_dealloc`로
종료되는 원인을 작은 텐서 검사로 재현했으며, 현재는 해당 context를 호출하지
않는다. 수식·gradient·preconditioner 업데이트는 기존 패키지와 일치한다.

Kron을 처음 사용할 때는 선택 의존성 `kron-torch==0.3.3`과 `opt-einsum==3.4.0`을
설치한다. eager einsum의 거대한 중간 텐서를 피하려면 opt-einsum이 필요하며,
누락 시 optimizer 생성 단계에서 설치 안내를 표시한다. 앞으로 사용하는
`walk-the-stork` 환경에는 설치를 완료했다.

```powershell
python -m pip install --no-deps -r RL/requirements-kron.txt
```

Kron 선택 시 학습 시작에 다음 안내를 한 번 출력한다.

> The Kron optimizer is generally recommended to use one-third of the learning rate used for the standard Adam optimizer. Please keep this in mind.

Learning rate를 자동으로 나누지는 않는다. `--learning-rate` 또는
`--learning_rate`로 실제 값을 지정한다. 기본 AdamW lr `0.00025`의 1/3을
사용하는 명령은 다음과 같다.

```powershell
python -m RL.train_pqn --total-timesteps 24000000 --output ("RL/results/walk-the-stork/pqn_kron_" + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')) --optimizer kron --learning-rate 8.333333333333333e-5 --final-epsilon 0.001 --plasticity-interval 10
```

선택 옵션을 추가한 것이며 논문의 모든 네트워크 구조·실험 설정을 함께 재현한
것은 아니다.

**Weight decay**는 `--weight-decay` 또는 `--weight_decay`로 지정하며 기본값은
**0.0(끔)**이다. PyTorch AdamW의 자체 기본값 0.01에 의존하지 않고 항상 사용자
설정값을 전달한다. AdamW와 Kron은 decoupled decay, 기존 Adam은 gradient에
L2 항을 더하는 방식이다. 값은 유한한 0 이상의 실수여야 한다.

AdamW와 Kron 모두 `ndim >= 2`인 파라미터만 decay하므로 현재 MLP에서는 세
Linear의 행렬 weight만 포함하고 bias와 LayerNorm은 제외한다. AdamW는 두
parameter group으로 나누어 2차원 미만 그룹의 decay를 0으로 설정한다.
기존 Adam 선택 시에는 gradient가 있는 모든 파라미터에 L2 항을 적용한다.
이는 weight norm 로깅에서 normalization과 bias를 제외하는 규칙과 별개다.

예를 들어 decay 0.01을 사용하는 명령은 다음과 같다. 이 값은 실행 예시이며
황새 게임에서 최적값을 검증한 것은 아니다.

```powershell
python -m RL.train_pqn --total-timesteps 24000000 --output ("RL/results/walk-the-stork/pqn_adamw_" + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')) --weight-decay 0.01 --final-epsilon 0.001
python -m RL.train_pqn --total-timesteps 24000000 --output ("RL/results/walk-the-stork/pqn_kron_" + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')) --optimizer kron --learning-rate 8.33e-5 --weight-decay 0.01 --final-epsilon 0.001
```

실제 decay 값은 `config.json`과 체크포인트에
기록한다. 과거 체크포인트에 저장된 `optimizer=adam`/`kron` 선택은 유지하며,
`weight_decay`가 없는 과거 설정은 0으로 해석한다.

| 설정 | 값 |
|---|---:|
| 기본 optimizer | AdamW |
| AdamW learning rate | 0.00025 |
| weight decay | 0.0 |
| gamma | 0.99 |
| Q(lambda) lambda | 0.65 |
| 환경 수 | 128 |
| 환경별 rollout 길이 | 32 |
| minibatch 수 | 32 |
| update epochs | 2 |
| loss | MSE |
| gradient norm 상한 | 10 |
| epsilon | 1.0 → 0.01 |
| epsilon 감소 구간 | total timesteps의 10% |
| learning-rate annealing | 끔 |
| hidden width | 256 |
| 평가 주기 | 100 rollout iterations |
| seed | None, 참고 기본값 유지 |

사용자 지시에 따라 LayerNorm은 켰다. 참고 환경 전용 frame skip, 공/이미지,
attention, 대칭 augmentation, 10,800프레임 상한은 황새 환경에 적용하지 않는다.
total timesteps는 환경 128개에서 발생한 전이 수의 합이다.

## SIGReg 선택 옵션

[Stable Deep Reinforcement Learning via Isotropic Gaussian Representations](https://arxiv.org/abs/2602.19373)의
[공식 PQN 구현](https://github.com/asahebpa/IsoGaussian-DRL/blob/26486bc5158ec716a6f38105f2a8687270ff6b6d/pqn.py)을
기준으로 SIGReg를 추가했다. `--sigreg-lambda`가 보조 loss의 계수이며,
기본값 **0은 비활성화**다. AdamW, Adam, Kron 모두 함께 사용할 수 있다.

각 optimizer minibatch에서 마지막 hidden 층의 **ReLU 직전** 값
`z_n∈R^256`을 사용한다. LayerNorm을 켰다면 LayerNorm 이후 값이다.
공식 모델도 마지막 trunk activation을 생략한 signed representation에 SIGReg를
적용한 뒤, Q head에서 ReLU → Linear를 실행한다. 이 저장소의 마지막 ReLU 직전
값에 적용하는 방식과 위치가 같다. 기존 Q 경로와 체크포인트 키는 유지한다.
입력과 네트워크 크기는 황새 환경용이므로 논문의 Atari 네트워크 전체를 재현한
실험은 아니다. 기존 rank/dormancy 지표는 계속 ReLU 출력을 쓴다.

매 업데이트마다 정규분포에서 방향 벡터를 뽑아 단위 길이로 정규화한다.
`u_k=a_k/(||a_k||₂+10^-12)`, 투영 `s_kn=u_kᵀz_n`에 대해

$$\hat c_k(t)=\frac1N\sum_n\cos(ts_{kn}),\qquad
\hat d_k(t)=\frac1N\sum_n\sin(ts_{kn}),$$

$$L_{\mathrm{SIGReg}}=\frac1{TK}\sum_{j,k}
\left[(\hat c_k(t_j)-e^{-t_j^2/2})^2+\hat d_k(t_j)^2\right],
\qquad L_{\mathrm{total}}=L_{\mathrm{TD}}+\lambda L_{\mathrm{SIGReg}}.$$

즉, 투영의 empirical characteristic function을 표준정규분포의 것과 맞춘다.
공식 구현처럼 real/imaginary 항을 모두 사용하고 균등 평균한다.
기본값은 `K=16`개의 투영, `T=8`개의 균등 주파수 지점 `[-5,5]`다.
`--sigreg-num-slices`, `--sigreg-num-t`, `--sigreg-t-max`로 변경할 수 있다.
방향은 매 minibatch마다 새로 뽑으며 replay buffer나 별도의 표본 256개를 쓰지 않는다.
PQN 기본 minibatch 크기는 128이다. Plasticity 진단의 256 표본과는 다른 계산이다.

논문 Appendix E의 Table 8은 투영 16개, 주파수 8개, 최대 주파수 5.0을 명시한다.
Table 9는 계수 `0.2`와 `1.0` 중 게임/알고리즘별 AUC가 더 좋은 값을 선택한다.
예시 계수 `0.2`는 그 후보 중 하나이며, 이 게임의 최적값을 검증한 것은 아니다.
`0`으로 설정하면 기존 학습 경로를 쓰며 SIGReg 방향을 샘플링하지 않는다.

```powershell
conda activate walk-the-stork
python -m RL.train_pqn --total-timesteps 24000000 --output ("RL/results/walk-the-stork/pqn_sigreg_" + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')) --optimizer adamw --sigreg-lambda 0.2 --final-epsilon 0.001 --plasticity-interval 10
```

Kron과 함께 쓰려면 `--optimizer kron --learning-rate 8.333333333333333e-5`로
optimizer와 실제 learning rate를 지정한다. SIGReg 때문에 lr을 자동 변경하지 않는다.

SIGReg 사용 시 TensorBoard에는 다음 값을 기록한다. 매 rollout의 모든
minibatch/epoch loss를 평균하며, loss는 해당 업데이트의 backward 이전 값이다.

| TensorBoard tag | 의미 |
|---|---|
| `train/loss`, `train/td_loss` | 기존 TD MSE/Huber loss |
| `train/total_loss` | 실제 backward한 TD + 가중 SIGReg loss; 비활성화 시 TD와 동일 |
| `train/sigreg_loss` | 계수를 곱하기 전 SIGReg loss |
| `train/sigreg_weighted_loss` | `lambda × sigreg_loss` |
| `train/sigreg_real_loss` | real characteristic-function MSE |
| `train/sigreg_imaginary_loss` | imaginary characteristic-function MSE |

SIGReg 전용 네 지표는 활성화했을 때만 기록한다. 설정·표현 위치·공식 commit은
`config.json`과 TensorBoard의 `run/config`에 남고, SIGReg 설정은 체크포인트에도
저장한다. 추가 패키지는 필요하지 않다.

## PPO 선택과 기본값

`--algorithm ppo`를 추가하면 PPO를 실행한다. 생략하거나 `--algorithm pqn`이면
기존 PQN을 실행한다. 기존 entry point `RL.train_pqn`을 유지하고, 알고리즘 공용
이름인 `RL.train`도 같은 CLI로 사용할 수 있다. 물리 환경·입력 정규화·보상·진행률
바·TensorBoard·정기 평가·best/latest/final 체크포인트 구조를 공유한다.

참고 소스는 벡터 관측/이산 행동용
[CleanRL ppo.py](https://github.com/vwxyzjn/cleanrl/blob/e421c2e50b81febf639fced51a69e2602593d50d/cleanrl/ppo.py)다.
Atari 전용 CNN/프레임 스택 버전이 아니다. PPO 목적함수·GAE·rollout/update 설정은
이 소스를 따르고 황새 환경과 logging 설정은 기존 프로젝트를 유지한다.
사용자 요청에 따라 optimizer·learning rate schedule·gradient clipping·모델·초기화는
PQN과 맞췄다. PPO의 LayerNorm 기본값은 사용자 요청에 따라 끔이며,
`--layer-norm`을 지정할 때만 사용한다. Actor와 critic은 hidden layer를 공유하고
마지막 출력층만 분리한다.

| 설정 | PPO 기본값 |
|---|---|
| optimizer | AdamW, epsilon `1e-8`, betas `(0.9, 0.999)`; PQN과 동일 |
| learning rate | `2.5e-4` 고정; PQN처럼 annealing 기본 끔 |
| 환경 수 / 환경별 rollout | `4 / 128` |
| rollout batch / minibatch 크기 | `512 / 128` |
| minibatch 수 / update epochs | `4 / 4` (rollout당 16 optimizer steps) |
| gamma / GAE lambda | `0.99 / 0.95` |
| policy clip coefficient | `0.2` |
| value loss clipping | 켬, 범위 `0.2` |
| advantage normalization | minibatch별 평균/표준편차, 켬 |
| entropy coefficient / value coefficient | `0.01 / 0.5` |
| gradient norm 상한 | `10.0`, 공유 trunk와 양쪽 head 전체에 적용 |
| target KL | `None` (KL 조기 종료 끔) |
| 공유 trunk | `3 → Linear(256) → ReLU → Linear(256) → ReLU` |
| PPO LayerNorm | 기본 끔; `--layer-norm`을 지정하면 각 Linear 뒤/ReLU 앞에 적용. PQN 기본값은 켬 |
| actor / critic output | 공유 특징 `256 → 3` logits / `256 → 1` value |
| 초기화 | PQN과 같은 PyTorch 기본값: Linear weight/bias `U(-1/sqrt(fan_in), +1/sqrt(fan_in))`, LayerNorm weight 1/bias 0 |
| seed / cuDNN deterministic | `1 / True` |
| weight decay / SIGReg coefficient | `0 / 0` |
| 평가 / plasticity 측정 주기 | `100 / 10` rollout iterations (프로젝트 logging 설정) |

CleanRL 소스의 학습 예산은 500,000이다. 이 프로젝트에서는 기존 CLI처럼
`--total-timesteps`를 명시적으로 받아 사용자가 예산을 결정한다. 마지막의 불완전
rollout은 실행하지 않으므로 500,000을 지정하면 실제 499,712 transitions다.
원래 시작점, 생존 `+0.01`/낙하 `-1`, float64 물리, 입력
`((b+180)/360, v/100, q/100)`은 PQN과 같다.

```powershell
conda activate walk-the-stork
python -m RL.train_pqn --algorithm ppo --total-timesteps 500000 --output ("RL/results/walk-the-stork/ppo_" + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
```

학습에서는 Categorical policy에서 행동을 샘플링하고 평가는 actor logits의 argmax로
한 에피소드를 진행한다. PPO에는 epsilon-greedy를 쓰지 않으므로
`--final-epsilon` 등의 PQN 전용 인자를 같이 지정하면 명확한 오류를 표시한다.
PQN에도 PPO 전용 인자를 잘못 지정하면 오류를 표시한다.

PPO는 GAE로 advantage와 return을 계산한 다음 clipped policy loss와 value loss를
사용한다. 낙하 termination에서는 bootstrap을 0으로 하고, 환경에 선택적인 시간
제한을 설정한 경우에는 reset 이전 관측의 value를 bootstrap하되 GAE를 다음
에피소드로 연결하지 않는다. 기본 환경에는 시간 제한이 없다.

$$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad
A_t=\delta_t+\gamma\lambda A_{t+1},\qquad R_t=A_t+V(s_t),$$

$$L_{\mathrm{policy}}=-\mathbb E\left[\min(r_t^{\mathrm{ratio}}A_t,
\operatorname{clip}(r_t^{\mathrm{ratio}},1-\epsilon,1+\epsilon)A_t)\right],
\qquad r_t^{\mathrm{ratio}}=\exp(\log\pi_\theta(a_t|s_t)-\log\pi_{\mathrm{old}}(a_t|s_t)),$$

$$L=L_{\mathrm{policy}}-0.01\,\mathbb E[H(\pi_\theta)]+0.5L_{\mathrm{value}}.$$

종료 경계의 mask는 첫 식에 생략했으며 코드에서는 위 설명대로 처리한다.
여기서 clip의 `epsilon=0.2`는 PQN 탐험 확률과 다른 값이다. Value loss에는
CleanRL과 같이 squared error에 `0.5`를 곱하고, unclipped/clipped loss 중 큰 값을 쓴다.

변경 가능한 주요 인자는 `--num-envs`, `--num-steps`, `--num-minibatches`,
`--update-epochs`, `--hidden-size`, `--learning-rate`, `--gamma`, `--gae-lambda`,
`--clip-coef`, `--ent-coef`, `--vf-coef`, `--max-grad-norm`, `--target-kl`다.
`--anneal-lr`로 선택적으로 선형 learning rate 감소를 켤 수 있다.
`--layer-norm`으로 PPO의 LayerNorm을 켤 수 있다.
`--no-norm-adv`, `--no-clip-vloss`, `--no-layer-norm`으로 해당 기능을 끌 수 있다.
바꾼 값은 실행 metadata에 저장한다.

PPO도 `--optimizer adamw`/`kron`, `--weight-decay`, `--sigreg-lambda`를 지원한다.
AdamW/Kron은 기존처럼 2차원 이상 파라미터만 decay한다. SIGReg를 선택하면
공유 trunk의 마지막 ReLU 직전 signed representation에서 loss를 한 번 계산해
PPO loss에 계수만큼 더한다. PQN과 같은 표현 위치이며, 기본값에서는 이 추가 계산을 하지 않는다.

PPO 로그는 `train/policy_loss`, `train/value_loss`, `train/policy_entropy`,
`train/approx_kl`, `train/clip_fraction`, `train/explained_variance`, `train/mean_v`,
`train/loss`, `train/total_loss`다. Minibatch/epoch 값은 실제 실행한 업데이트 전체를
평균한다. Return 분산이 0이면 explained variance는 정의되지 않으므로 기록을 건너뛴다.
PPO에는 TD loss·mean Q·epsilon 점을 기록하지 않는다.

Plasticity는 PQN과 같은 함수로 공유 trunk에서 한 번 측정한다.
최근 rollout에서 기본 hidden width에 맞춰 표본 256개를 선택한다.
`plasticity/effective_rank`, `dormant_neuron_ratio`, `average_unit_sign_entropy`와
층별 지표를 PQN과 같은 태그로 기록한다. Rank는 마지막 hidden의 ReLU 이후,
dormancy는 두 hidden의 ReLU 이후, sign entropy는 각 ReLU 직전 값을 사용한다.
Actor/critic별로 중복 측정하지 않는다. Rollout에 관측이 256개보다 적으면 전체를 사용한다.

Weight norm은 PPO actor 출력층을 `plasticity/weight_norm_actor`, critic 출력층을
`plasticity/weight_norm_critic`으로 기록한다. PQN은 Q 출력층을 `weight_norm_critic`으로
기록한다. Bias는 제외한다. `RL.evaluate_checkpoint`, `RL.play_game`, `RL.verify_game`,
`RL.plot_results`는 algorithm 필드를 읽어 PPO를 처리하며, 과거 체크포인트에
algorithm이 없으면 PQN이다.
새 PPO 체크포인트는 `network_architecture=shared`를 저장하며 이 필드가 없는 이전
PPO 체크포인트는 기존의 별도 Tanh actor/critic 구조로 읽는다.

공유 trunk/actor의 초기화·출력·plasticity는 같은 seed의 PQN과 일치함을 확인한다.
GAE와 PPO 전체 rollout 업데이트는 동일한 모델/optimizer를 사용하는 원본 CleanRL
루프와 대조한다. 경계 처리·KL 조기 종료·CPU/CUDA optimizer 조합·
SIGReg·diagnostics·체크포인트를 단위 테스트로 검증한다. 공통 runner의 로그 검사는
학습 업데이트를 mock 처리한다. 실제 학습 job은 사용자가 실행한다.

## 실행 환경

앞으로 **`walk-the-stork` conda 환경**을 사용한다. 2026-10-03에 이 환경의
CPU PyTorch 2.0.1을 **PyTorch 2.7.1+cu126**으로 교체하고 TensorBoard와
Kron 선택 의존성을 설치했다. GTX 1660 SUPER에서 CUDA 사용을 확인했다.
Python 3.10.21, NumPy 1.24.4, TensorBoard 2.21.0, tqdm 4.70.1,
kron-torch 0.3.3, opt-einsum 3.4.0 조합에서 CPU/CUDA 테스트를 통과했다.
기존 NumPy와 나머지 환경 패키지 버전은 유지했다.

같은 환경을 다시 설정할 때는 다음을 사용한다. Windows Kron은 Triton 없이
eager 실행하므로 선택 패키지는 `--no-deps`로 설치한다.

```powershell
conda activate walk-the-stork
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r RL/requirements.txt
python -m pip install --no-deps -r RL/requirements-kron.txt
```

앞으로 학습은 사용자가 직접 실행하고 TensorBoard로 확인한다.
에이전트는 요청받았을 때만 결과를 분석하며, 학습 중 반복 조회나 대기하지 않는다.

PowerShell에서 학습을 시작한다. 출력 폴더는 실행마다 새 이름을 사용해야 한다.
```powershell
Set-Location 'D:\RL-walk-the-stork'
$pqnPython = 'C:\Users\tkddu\miniconda3\envs\walk-the-stork\python.exe'
$pqnRun = 'RL/results/walk-the-stork/pqn_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
& $pqnPython -m RL.train_pqn --total-timesteps 23998464 --output $pqnRun
```

epsilon은 CLI에서 덮어쓸 수 있다. `--start-epsilon`, `--final-epsilon`,
`--exploration-fraction`의 기본값은 각각 1.0, 0.01, 0.10이다.
밑줄 표기(`--final_epsilon` 등)도 지원한다. 예를 들어 마지막 탐험 확률을 0으로
설정하고 전체 학습량의 첫 30% 동안 감소시키려면 다음처럼 실행한다.

```powershell
& $pqnPython -m RL.train_pqn --total-timesteps 24000000 --output $pqnRun --final_epsilon 0.0 --exploration_fraction 0.30
```

조건은 `0 <= final_epsilon <= start_epsilon <= 1`,
`0 <= exploration_fraction <= 1`이다. 사용한 값은 `config.json`과 체크포인트,
TensorBoard의 `run/config`에 저장된다. 파일의 기본 설정은 변경하지 않는다.

학습 시작 시 생성된 모델에서 읽은 구조도를 먼저 표시한다. Linear 입력/출력 크기,
활성화, 실제 LayerNorm 사용 여부, PPO의 공유 trunk와 actor/critic 출력 분기,
파라미터 수를 볼 수 있다. 그 아래에는 실제 적용된 optimizer/lr, 요청/실제 timestep,
batch/minibatch 크기, 알고리즘별 하이퍼파라미터, SIGReg, 로그 주기, 환경 설정을
표로 표시한다. CLI로 변경한 값도 반영하며, 초기 안내는 한 번만 출력한다.
같은 내용을 결과 폴더의 `startup_summary.txt`와 TensorBoard Text 탭의
`run/summary`에 저장한다. 별도 옵션이나 추가 패키지는 필요 없다.

이후 콘솔은 `tqdm` 진행률 바 한 줄로 진행률, 누적 timestep, 경과/예상 남은 시간,
처리 속도와 `loss`, `eps`, `eval`, `best`를 표시한다. `eval`은 최근 greedy 평가의
안전 프레임, `best`는 지금까지의 최고 안전 프레임이다. 평가 중에는 `PQN eval`로
표시한다. 기존 iteration별 JSON 출력은 제거했고 시작 안내와 종료 요약만 출력한다.
출력을 파일로 리다이렉트하면 진행률 바는 끈다. 상세 학습 로그는 TensorBoard에 남는다.
이 변경은 다음 실행부터 적용된다.

다른 PowerShell 창에서 TensorBoard를 실행하고 http://localhost:6006 을 연다.

```powershell
& 'C:\Users\tkddu\miniconda3\envs\walk-the-stork\python.exe' -m tensorboard.main --logdir 'D:\RL-walk-the-stork\RL\results' --port 6006
```

이벤트 파일은 실행 폴더의 `tensorboard/`에 저장한다. X축은 모든 환경의 누적 전이 수다.
학습은 `train/`, 평가는 `eval/`, plasticity와 출력층 norm은 `plasticity/`에 기록한다.
게임·알고리즘·SIGReg 사용 여부별 정확한 항목은 [LOGGING_DESIGN.md](LOGGING_DESIGN.md)에 정리했다.
두 게임 모두 매 에피소드 종료 때 `train/episode_return`, `train/score`를 개별 기록한다.
평가는 `eval/score`를 기록하며, 기존 `eval/distance_m` 태그는 사용하지 않는다.
황새 score는 표시 거리(m), 고군분투 score는 원본 동전·보너스 점수다.
고군분투 동전 추첨은 별도 RNG로 처리하므로 관측·보상·맵 추첨은 유지한다.
황새에만 `v_min`, `v_max`, 고군분투에만 클리어율을 기록한다.
PPO의 `mean_value`는 `train/mean_v`로 표시한다.
무작위 정책 baseline은 모든 게임에서 100 에피소드 평균으로 계산하여
`baseline_random_episode_return`에 남긴다. `--baseline-episodes`로 횟수를 변경할 수 있다.
Text는 `run/config`, `run/summary`다.

CSV 및 매 iteration의 상태 JSON 쓰기는 제거했다. 설정·모델 체크포인트·종료/중단 상태는
resume을 위해 유지하며, 최근 에피소드의 클리어 기록도 체크포인트에 저장한다.
이벤트는 약 10초 간격으로 flush하며 정상 종료·예외 발생 시 writer를 닫는다.
평가 주기는 `--eval-interval` 설정을 따른다.
현재 Python 환경에는 TensorBoard가 설치되어 있다. 다른 환경에서는 CUDA에 맞는
PyTorch를 준비하고 `RL/requirements.txt` 의존성을 설치한다.

기존 10개 run은 선택한 항목을 TensorBoard로 옮긴 뒤 CSV 30개를 삭제했다.
이전 이벤트는 `measurements/tensorboard_archive_*/`에 보관했다.
변환 내역은 `measurements/tensorboard_only_migration_20261004.json`에 있다.
기존 실행의 소스 hash는 학습 시작 당시 코드에 해당한다.
기존 로그에 없었던 plasticity나 각속도 값은 소급 복원하지 않는다.

체크포인트를 한 에피소드 재평가하거나 테스트를 실행하는 명령은 다음과 같다.

```powershell
& $pqnPython -m RL.evaluate_checkpoint RL/results/walk-the-stork/RUN_NAME/best.pt
& $pqnPython -m unittest RL.test_env RL.test_physics RL.test_pqn -v
```

학습 곡선은 matplotlib가 설치된 기존 환경으로 생성할 수 있다.

```powershell
& 'C:\Users\tkddu\miniconda3\Scripts\conda.exe' run -n walk-the-stork --no-capture-output python -m RL.plot_results RL/results/walk-the-stork/RUN_NAME
```

작업 디렉터리는 이 저장소의 루트다. 학습 의존성은 torch, numpy, tensorboard, tqdm이다.
기본 device 선택은 참고 코드처럼 CUDA가 있으면 CUDA, 없으면 CPU다.
스레드 과다 사용을 피하도록 PyTorch CPU 스레드는 1개를 사용한다.

## 검증과 결과

### Plasticity 지표

다음 학습부터 TensorBoard의 `plasticity/`에 세 지표를 추가로 기록한다. 정의는
[AID Appendix G.1.2](https://arxiv.org/pdf/2502.01342)를 기준으로,
[Kumar et al.](https://arxiv.org/pdf/2010.14498),
[Sokar et al.](https://proceedings.mlr.press/v202/sokar23a/sokar23a.pdf),
[Lewandowski et al.](https://arxiv.org/pdf/2410.20634)의 원문 설명도 확인했다.

기본 주기는 **10 rollout iterations(40,960 transitions)**다. 첫 iteration과
마지막 iteration에도 측정한다. 가장 최근에 수집한 rollout의 관측
`agent.obs_buf`를 `(32×128, 3)`으로 펼치고 256개 인덱스를 균등하게 중복 없이
선택한다. 같은 값의 상태가 반복돼도 제거하지 않는다. 완주 에피소드를 기다리지
않으며, 기존 학습과 같은 정규화된 입력을 쓴다. 세 지표는 동일한 관측 표본에서,
해당 rollout의 optimizer 업데이트를 마친 모델을 사용하여 측정한다.
hidden size를 바꾸면 표본 수도 그 크기를 따른다. 전체 rollout이 더 작으면
있는 표본을 모두 사용하고 실제 개수는 `plasticity/sample_size`에 기록한다.

학습과 독립적인 numpy RNG로 표본을 선택하고, 모델은 임시 eval/no_grad 상태로
계산한다. 원래 module mode와 hook을 복구하며 가중치·gradient·학습 RNG를 바꾸지
않는다. 모델 계산은 기존 device/float32를 사용하고 지표의 SVD와 집계는 CPU
float64를 사용한다. 정의·표본·측정 시점은 실행 `config.json`에도 기록한다.

**Effective rank — `plasticity/effective_rank`**

출력층 직전, 두 번째 ReLU의 출력을 행으로 쌓은 비중심화 특징 행렬
`Φ∈R^(256×256)`에서 특이값을 계산한다. 값들을 내림차순으로 `σᵢ`라 하면

$$\operatorname{srank}_{0.01}(\Phi)=
\min\left\{k:\frac{\sum_{i=1}^{k}\sigma_i}{\sum_j\sigma_j}\ge0.99\right\}.$$

특이값을 제곱하거나 평균을 빼지 않는다. 모든 특징이 0이면 0으로 정의한다.
Shannon entropy 기반의 다른 effective rank와 구분한다. 256개 특이값이 동일할 때
값은 254이며, 256 표본/256 hidden width에서 이 정의의 최대값이다.

**Dormant neuron ratio — `plasticity/dormant_neuron_ratio`**

각 hidden layer의 ReLU 출력 `hᶩᵢ(x)`에 대해

$$a_i^l=\frac1N\sum_n|h_i^l(x_n)|,\qquad
s_i^l=\frac{a_i^l}{\frac1{H_l}\sum_j a_j^l}.$$

AID의 `τ=0` 기준에 맞춰 `sᶩᵢ≤0`인 뉴런 비율을 기록한다. 표본에서 활성화가
한 번도 양수가 아니었던 뉴런에 해당한다. 한 층 전체가 0이면 그 층은 100%
dormant로 처리한다. 출력층은 제외하며 전체 지표는 두 hidden layer의 모든
뉴런을 모은 비율이다(현재 512개). `…_layer_1`, `…_layer_2`도 따로 기록한다.
지표 값은 0–1이며 백분율이 아니다. 낮은 양수 활성화도 포함하는 `τ=0.1` ReDo
재초기화 기준과는 구분한다.

**Average unit sign entropy — `plasticity/average_unit_sign_entropy`**

LayerNorm을 거친 **ReLU 직전** 값 `zᶩᵢ(x)`에서

$$p_i^l=\frac1N\sum_n\mathbf1[z_i^l(x_n)>0],\qquad
E_i^l=-p_i^l\log_2p_i^l-(1-p_i^l)\log_2(1-p_i^l).$$

`0 log 0=0`, 정확히 0인 값은 비양수 쪽으로 분류한다. 각 뉴런의 엔트로피를
계산한 뒤 출력층을 제외한 모든 hidden 뉴런에 대해 평균한다. 항상 같은 부호면
0, 양수와 비양수가 절반씩이면 1이다. 층별 `…_layer_1`, `…_layer_2`도 기록한다.
원문에 표시된 `E[sgn(h)]` 식은 그대로 구현하면 엔트로피가 되지 않는다. 원문의
“부호의 엔트로피”, “최댓값 1”, “절반 양수”라는 설명에 맞춰 위 binary Shannon
entropy로 구현했다. 부호의 평균이나 평균 활성화의 부호로 대체하지 않는다.

각 지표와 층별 값은 TensorBoard에 기록한다. 측정하지 않은 iteration에는 새 점을 찍지 않는다.

**출력층 Weight norm**

- `plasticity/weight_norm_actor`: PPO actor의 마지막 Linear weight.
- `plasticity/weight_norm_critic`: PQN의 마지막 Q Linear 또는 PPO critic의 마지막 Linear weight.

값은 `sqrt(sum_ij W_ij²)`인 Frobenius norm이다. Bias는 제외한다.
다른 plasticity 지표와 같은 `--plasticity-interval` 주기로 optimizer 업데이트 후 측정한다.

기존 학습 명령 그대로 실행하면 적용된다. 주기를 바꾸려면
`--plasticity-interval 1`(매 rollout) 또는 `--plasticity-interval 100`을 추가한다.
이미 실행 중인 학습에는 적용되지 않으며, 과거 로그에 표본이 저장되어 있지 않아
이전 학습 전체의 지표를 소급 복원할 수는 없다.

```powershell
& $pqnPython -m unittest RL.test_plasticity RL.test_pqn -v
```

- 배치 물리를 독립적인 scalar SWF 순서와 CPU/CUDA 모두에서 대조했다.
- 실제 엔진에 남아 있는 rotation probe의 세 반사실 행동 결과를 대조했다.
- 각도 ±180 경계, 각속도 비환산, 한 프레임 늦은 낙하 확정, 점수 누적,
  개별 환경 reset, truncation 시 reset 전 관측의 bootstrap을 검사했다.
- 고정 참고 소스에서 class를 추출해 모델 출력, Q(lambda) target,
  minibatch 학습 후 전체 가중치가 같은지 검사했다.

각 실행은 TensorBoard 이벤트, `config.json`, `status.json`, `startup_summary.txt`,
`best.pt`, `latest.pt`, `final.pt`, `results.json`을 저장한다.
무작위 baseline은 config와 TensorBoard에 저장한다. 평가 점수는 각도 안전 구간에 남은 `safe_frames`로 비교한다.
`frames`는 낙하 확정 프레임을 포함하므로 둘은 다를 수 있다.
점수는 원본 X/xs 누적식을 사용하며 낙하 애니메이션 이후 추가 이동은 재생하지 않는다.

`status.json`의 `completed`는 해당 실행의 timestep 예산 완료를 뜻한다.
최적성, 무한 생존, 실제 엔진에서의 동일 성능을 증명하지 않는다.
코드와 runtime 버전, 참고 commit, seed 상태 식별자와 설정은 실행별 metadata에 남긴다.
보정 실행은 `run_kind=calibration`으로 분리하며 정식 학습량에 포함하지 않는다.

## 2026-10-02 정식 실행 예산

- 보정 실행: `results/walk-the-stork/calibration_batched_logging_20261002/`.
- 409,600 timestep, 평가 포함 61.90초, 약 6,618 timestep/초.
- 목표 학습 시간 3,600초에 맞춰 약 24,000,000 timestep을 선택했다.
- 실제 예산은 rollout 배수인 **23,998,464 timestep / 5,859 iterations**다.
- 정식 실행: `results/walk-the-stork/pqn_1h_20261002/`.
- 예측 시간 약 60.4분. 준비·테스트·보정 시간은 별도다.
- greedy 에피소드 길이와 PC 부하에 따라 실제 시간은 달라질 수 있다.

## 저장한 모델로 실제 게임 플레이

`RL.play_game`은 Ruffle의 실제 `(b,v,q)`를 받아 체크포인트의 greedy 행동을 적용한다.
체크포인트에 저장된 관측 정규화를 사용하며 탐험은 하지 않는다. 원본 SWF는 덮어쓰지
않고 출력 폴더에 입력·로그 연결용 SWF를 생성한다. 기존 로컬 FFDec/Java 캐시와
`emulator/ruffle.exe`가 필요하다. 학습을 실행하는 명령이 아니다.

```powershell
Set-Location 'D:\RL-walk-the-stork'
$pqnPython = 'C:\Users\tkddu\miniconda3\envs\walk-the-stork\python.exe'
$playOutput = 'measurements/pqn_gameplay/' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
& $pqnPython -m RL.play_game RL/results/walk-the-stork/pqn_20261003_011058_056/best.pt --output $playOutput --auto-start --buffer-steps 64
```

기본 속도는 원본의 30fps이며, 녹화는 별도로 사용자가 진행한다. `--auto-start`는
파일을 모두 읽은 뒤 원래 게임 시작 프레임으로 이동한다. 상태를 주입하지 않는다.
검증을 빠르게 할 때는 `--frame-rate 240`을 추가할 수 있다. 출력 폴더는 새 경로여야 한다.

`--buffer-steps 1`은 매 프레임 실제 상태로 추론한다. `64`는 현재 실제 상태에서
64개까지의 행동을 미리 계산한다. 매 프레임 예상 상태와 실제 상태를 비교하고
b/v 오차가 `1e-8`, q 오차가 `1e-9`를 넘으면 버퍼를 폐기하여 다시 계산한다.
다음 행동이 준비되지 않았을 때 게임의 물리와 점수 진행을 잠시 기다린다.
따라서 벽시계 재생 시간은 고정 30fps 에피소드 시간보다 길어질 수 있다.
행동 버퍼를 모두 사용하면 마지막 행동 적용 직후의 실제 상태로 즉시 다음 행동을
요청한다. `buffer-steps 1`에서도 현재 프레임의 물리 계산 직후 요청하기 때문에
다음 enterFrame까지의 시간을 통신·추론에 사용할 수 있다. 응답이 늦으면 기존처럼
진행을 기다리며, 도착하지 않은 행동이나 이전 행동을 대신 적용하지 않는다.
작은 상태 오차도 행동 경계를 바꿀 수 있으므로 버퍼의 정책 일치 여부는 아래의
사후 검사로 확인한다.

```powershell
& $pqnPython -m RL.verify_game $playOutput
```

검사는 실제 실행된 모든 상태에서 CPU 단일 관측 greedy 행동을 다시 계산하고,
실제 행동·물리 전이·낙하 판정과 비교한다. `verification.json`에 결과를 저장한다.
`engine_states.csv`는 실행된 프레임이고, `policy_inputs.csv`는 예측한 행동 구간으로
재계산 때문에 실행되지 않은 상태나 중복 프레임이 포함될 수 있다.
`plan_elapsed_ms`는 해당 구간 계산 시작부터 각 예측 행까지 걸린 시간이다.
입력 연결과 대기·속도 변경이 있는 실제 엔진 검증이며, 수정 없는 SWF의 일반
벽시계 플레이와는 구분한다.

`--buffer-steps 1 --profile-steps 300`을 추가하면 실제 300프레임만 실행하고
`profiled` 상태로 종료하며 `timing.csv`에 시간 측정을 남긴다. 전체 에피소드 완료를
뜻하지 않는다. 추론은 CPU 단일 스레드의 모델 forward 구간만 측정하고,
관측 정규화·argmax 및 서버 전체 처리 시간은 별도로 기록한다. Ruffle 측에서는
요청부터 응답 콜백, 응답 디코딩, 응답 준비부터 적용, 이전 적용부터 다음 요청까지를
`getTimer()`로 측정한다(1ms 해상도). 요청부터 콜백까지는 모델 계산을 포함한다.

```powershell
& $pqnPython -m RL.analyze_game_timing $playOutput --warmup 20
```

처음 20프레임을 제외하고 평균·중앙값·95백분위 및 실제 물리 진행 fps를
`timing_summary.json`에 저장한다. 서버 처리 시간을 뺀 요청·콜백 시간은 로컬 HTTP와
스레드 시작, Ruffle 콜백 스케줄링 등을 포함하는 추정값이다. 서로 다른 타이머의
해상도와 응답 쓰기 완료 시점 때문에 개별 추정값이 음수가 될 수도 있으므로 순수
네트워크 지연으로 해석하면 안 된다.
