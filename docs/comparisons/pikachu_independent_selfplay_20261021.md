# 좌우 독립 PPO self-play — 2026-10-21

사용자 요청에 따른 단일 실험이다. 이전 DuckLL 커리큘럼 실험과 별개로 두 모델을
새 seed2에서 처음부터 초기화한다. 마지막 추가 요청에 따라 lr은 **0.0001**이다.

```text
정규화 35특징 ─ 실제 코트 태그 ┬ 왼쪽: 35→512 ReLU→512 ReLU→policy18/value1
                              └ 오른쪽:35→512 ReLU→512 ReLU→policy18/value1
```

각 네트워크와 AdamW 상태는 독립적이다. 코트 안에서는 actor/critic이 은닉층을
공유한다. 환경은 35특징+코트 태그의36열을 전달하고 태그는 모델 선택에만 쓴다.
총581,670파라미터이며 어떤 기존 checkpoint도 불러오지 않는다.

| 항목 | 설정 |
|---|---|
| 알고리즘 | PPO, gamma=.99, GAE lambda=.95 |
| 상대 | 현재 왼쪽 모델 대 현재 오른쪽 모델, 양쪽 모두 학습 |
| 데이터 | 125물리세계 × 좌우2스트림 × 125프레임 = 31,250전이/rollout |
| 전체 예산 | 정확히30,000,000전이, 960rollouts |
| 코트별 예산 | 각15,000,000전이, 전체 물리 프레임도15,000,000 |
| 업데이트 | 코트별15,625샘플, minibatch125, 2epochs, 코트별250optimizer steps/rollout |
| optimizer | AdamW lr=1e-4고정, eps1e-8, weight decay0 |
| PPO 기타 | clip=.2, value clip사용, entropy=.01, value계수=.5, max grad norm10 |
| 모델 기타 | 고정 관측 정규화, ReLU, no LayerNorm, no SIGReg |
| 계산 | CPU, Torch1thread |
| 보상 | 득점+1/실점-1/진행0, 랠리timeout은 양쪽-1 |
| 랠리 제한 | 1,800물리프레임, 원작25FPS환산72초 |

정확한 예산을 위해 기존256스트림×128프레임 대신250×125를 사용했다.
일반 GAE를 각 선수 시계열에서 계산한 뒤 코트별 PPO로 갱신한다. 정책은 rollout
동안 고정되고 이후 두 optimizer로 각각 갱신된다. frozen 상대, 과거 정책 pool,
규칙봇 경험, 커리큘럼은 학습에 사용하지 않는다.

매 랠리 시작 및 autoreset마다 공 x를 **정수20~432에서 seed 기반 균등 추출**한다.
공 y=0, vx=0, vy=1과 선수 x=36/396은 원작값을 유지한다. 과거 공 좌표도 이번
초기 위치로 맞춰 가짜 초기 변위가 관측되지 않게 한다. 기존initial_jitter는false다.
원본physics.js/rand.js는 수정하지 않고 래퍼의 초기화만 확장했다.

DuckLL은 이전 성적과 비교할 **평가에만** 사용한다. 100rollout(3,125,000전이)마다
13설정×좌우1경기=26경기를 원작 시작 조건으로 평가한다. 종료 후best/final은
각260경기 서브 교차 감사로 확인한다. 이 평가 때문에 학습 상대가 바뀌지 않는다.
best는 중간 평가로 선택되며 학습이 끝나면 추가 재학습/연장/phase이동 없이 멈춘다.

검증 로그:

- `measurements/pikachu_selfplay_independent_regression_20261021.log`:18개/16.521초, OK.
- `measurements/pikachu_random_start_pipeline_regression_20261021.log`:26개/38.975초, OK.

새 테스트는 seed에 따른 공 x 재현성·양쪽 코트 분포·원작 선수/속도 유지·autoreset,
두 모델의 실제 PPO 가중치 변경과 optimizer상태 저장, 평가의 원작 시작 조건을 확인했다.
이는 성능 향상 증거가 아니다.

준비 명령은 `python -m experiments.pikachu.selfplay`다. 새manifest와 모델 그림,
소스SHA256, pinned Node, 사전 검증과fresh재초기화 증거는 실행group에 저장한다.
기존runtime.study의 WMI분리 supervisor, workspace mutex, 12GiB process job을 쓴다.
이번 실험이 Phase1통과 모델에서 출발한 Phase2라고 주장하지 않는다.
