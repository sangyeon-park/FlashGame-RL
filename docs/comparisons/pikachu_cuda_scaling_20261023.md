# 피카츄 CUDA num_envs 확장 측정 (2026-10-23)

현재 장비에서 시뮬레이션만 생성 가능한 수, PPO 수집·업데이트가 가능한 수, 처리량과 학습 설정의 권장 시작점을 구분했다. 기존 실행을 재개하거나 장기 학습하지 않았다.

## 측정 조건

- GTX 1660 SUPER 6GB, PyTorch 2.7.1+cu126, 공유 256×256 ReLU actor-critic, LayerNorm 없음.
- current_selfplay: num_envs는 학습자 stream 수이며 물리 세계 수는 절반. 관측 36, 행동 18.
- num_steps=32, num_minibatches=32, update_epochs=2, AdamW lr=0.00025, gamma=.99, lambda=.95. 환경 수만 변경했다. 따라서 B=32N, minibatch 크기=N도 함께 달라진다.
- 각 반복은 새 seed 2301/2302/2303, 2 update warmup 뒤 3 update 측정. 반복 순서를 뒤집었다. 표는 반복별 평균 시간의 중앙값에서 계산한 처리량이다.
- 환경만은 고정 행동 0, 32배치 warmup 뒤 128배치. PPO는 실제 정책·GAE·64 optimizer step 및 learner 통계를 포함한다.
- CUDA synchronize로 시간 경계 확인. 초기화·컴파일·평가·TensorBoard·checkpoint·plasticity 제외.
- 한도 탐색은 화면/브라우저 메모리를 남기기 위해 PyTorch allocator를 카드 메모리의 50% (약 3GiB)로 제한했다. 이는 하드웨어 전체 한도나 전체 GPU 사용량이 아니다.

## 반복 측정 결과

| num_envs | rollout 전이 수 | 환경만 frame/s | PPO 포함 frame/s | 수집+최적화 사이클 초 | PyTorch 최대 MiB | 3000만 전이의 사이클 수 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 16,384 | 891,211 | 21,419 | 0.765 | 22.9 | 1,831 |
| 1,024 | 32,768 | 1,687,724 | 44,203 | 0.741 | 29.5 | 915 |
| 2,048 | 65,536 | 3,258,313 | 87,180 | 0.752 | 41.9 | 457 |
| 4,096 | 131,072 | 7,315,878 | 178,557 | 0.734 | 64.3 | 228 |
| 8,192 | 262,144 | 14,533,298 | 335,572 | 0.781 | 107.2 | 114 |
| 16,384 | 524,288 | 7,762,262 | 505,596 | 1.037 | 191.4 | 57 |
| 32,768 | 1,048,576 | 4,355,061 | 673,259 | 1.557 | 365.6 | 28 |
| 65,536 | 2,097,152 | 3,863,959 | 867,239 | 2.418 | 710.9 | 14 |

## 용량 확인

| num_envs | PPO 결과 | PPO frame/s | PyTorch 최대 MiB |
|---:|---|---:|---:|
| 32,768 | 2 warmup + 1 측정 update 성공 | 674,350 | 364.4 |
| 65,536 | 2 warmup + 1 측정 update 성공 | 836,690 | 709.3 |
| 131,072 | 2 warmup + 1 측정 update 성공 | 836,525 | 1397.3 |
| 262,144 | 2 warmup + 1 측정 update 성공 | 943,211 | 2777.6 |
| 524,288 | 3GiB allocator 예산 초과 | — | — |

시뮬레이션만은 **1,048,576 stream / 524,288 세계**를 실제로 32 step 진행했다. 최대 PyTorch 할당 1277.0MiB, 고정 행동 처리량 3,532,377 frame/s. PPO buffer나 신경망을 할당하지 않은 별도 단회 검사다. 이보다 큰 값의 불가능성을 증명한 상한은 아니다.

## 권장값의 의미

- **학습 실험 시작: 8192~16384.** 현재 256-wide 모델에서 속도를 크게 높이면서 더 큰 rollout의 영향을 점검하는 시작값이다. 이 구간이 승률·표본 효율의 최적이라는 학습 결과는 아직 없다.
- **처리량 우선: 65536.** 131072에서는 처리량이 거의 늘지 않았고, 262144 단회 검사도 환경 수가 4배인 데 비해 처리량 증가는 제한적이었다. 메모리가 남아도 무조건 큰 값을 선택할 이유는 약하다.
- **실행 가능한 수와 학습에 적합한 수는 다르다.** 262144×32는 한 번에 8,388,608개 전이로, 3000만 예산에서는 수집→최적화 사이클이 3회뿐이다. 각 사이클에는 64번의 minibatch optimizer step이 있으므로 optimizer.step 자체가 3번이라는 뜻은 아니다.
- PPO의 병렬 actor N, horizon T에서 rollout batch는 NT다. [PPO 원 논문의 Algorithm 1](https://arxiv.org/pdf/1707.06347)과 현재 구현 모두 이 구조다. 환경 수 변경은 순수한 시스템 옵션 변경이 아니다.
- num_steps=32는 각 stream의 시간 길이이므로 환경 수를 늘려도 시간 방향의 credit assignment 길이가 늘어나지 않는다.
- 같은 minibatch 크기·평가 프레임 간격을 유지하려면 num_minibatches와 eval_interval도 별도 검토해야 한다. 예를 들어 N=16384에서 eval_interval=100은 52,428,800 전이 간격이다. 이번 벤치마크는 이 설정들을 자동 변경하지 않았다.
- 512-wide 모델, 독립 좌우 모델, league 상대 추론, DuckLL 평가의 비용은 이 표와 다르다. 이번 측정은 CUDA current_selfplay의 256-wide 공유 모델 기준이다.

## 재현 및 원자료

```powershell
python -m tools.benchmark.pikachu_cuda_scaling --output measurements/pikachu_scaling_new
python -m tools.benchmark.pikachu_cuda_scaling --counts 32768 65536 --capacity-counts 524288 --output measurements/pikachu_scaling_large_new
python -m tools.benchmark.pikachu_cuda_simulator_capacity --output measurements/pikachu_simulator_capacity_new
```

- `measurements\pikachu_cuda_scaling_20261023\results.json`
- `measurements\pikachu_cuda_scaling_large_20261023\results.json`
- `measurements\pikachu_cuda_simulator_capacity_20261023\results.json`

개별 시간·설정·초기 모델 hash·시작 시 source hash는 원자료에 보존했다. 동일 디렉터리의 JSON 요약은 표와 용량 검사의 기계 판독용 값이다.
