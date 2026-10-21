# 피카츄 배구 공개 프로젝트 상세 비교

확인일: **2026-10-17**. [기존 참고 목록](pikachu_volleyball_public_projects.md)에 있는 학습·환경 프로젝트 5개와 게임 엔진·평가 상대 2개를 조사했다.

README만 요약하지 않고 환경, 학습기, 평가 코드와 공개된 체크포인트의 JSON 메타데이터를 대조했다. **이번 조사에서 모델을 새로 학습하거나 공개 성능을 재현하지는 않았다.** 아래의 성능 숫자는 저자가 공개한 결과이며, 코드상의 한계는 정적 분석 결과다. 체크포인트는 ZIP 내부의 `data` JSON만 읽었으며 직렬화된 Python 객체나 모델 코드를 실행하지 않았다.

## 1. 전체 비교와 읽는 기준

| 프로젝트 | 실제 정책 입력 | 행동 | 학습 에피소드 | 학습 방식 | 확인되는 평가 근거 |
| --- | --- | --- | --- | --- | --- |
| hankluo6/Pikachu-VolleyBall-RL | 상태 벡터 10차원 | Discrete(18) | 한 랠리, 최대 1,000 step | PPO / ES / 각각의 self-play | 원작 규칙 AI 상대 10,000랠리 공개 표, 정책 간 대전 표 |
| v-ade-r/Pikachu-Volleyball-AI-RL | pika-zoo 35차원 × 2프레임 = 70차원 | Discrete(13) | 기본 15점 선승 경기 | 직접 구현한 PPO + 과거 상대 리그 | 학습 중 경기 승률, 양쪽 코트 평가 함수; 별도 정량 결과표는 확인하지 못함 |
| helpingstar/pika-zoo | 상태 벡터 35차원 | 기본 18개, 래퍼 적용 시 13개 | 기본 15점 선승 경기 | 환경 라이브러리; 학습 알고리즘을 지정하지 않음 | PettingZoo API·관측 검사; 학습 정책 성능표와 구분해야 함 |
| Lyusungwon/Alphachu | 색 마스크 영상 84×129 × 4프레임 | 지상/공중에 따라 의미가 달라지는 6개 매크로 | 한 랠리 | Ape-X 계열 분산 Double/Dueling DQN + PER | 원작 EXE 대전 영상, 학습 곡선, 점수 차 |
| LucaPalumbo/pikachu-volleyball-RL | 상태 벡터 17차원 | MultiDiscrete([3,3,2]) | 한 랠리, 최대 2,000 step | SB3 PPO, 원작 AI 학습 및 별도 self-play 스크립트 | 학습 로그, 화면 대전, 경기 실행 함수; 독립적인 대규모 승률표는 확인하지 못함 |
| gorisanson/pikachu-volleyball | 게임 엔진 내부 상태 | 방향·파워히트 입력 | 게임의 랠리/경기 | 역공학한 물리·규칙 AI | 게임 구현의 기반; RL 성능 실험이 아님 |
| DuckLL/pikachu-volleyball | 게임 내부 상태와 궤적 예측 | 규칙이 생성한 방향·파워히트 입력 | 게임의 랠리/경기 | 예측·서브·수비 규칙 AI | 대전·회귀 검사 기반; 공개 RL 학습 결과가 아님 |

### MDP의 상태와 신경망 관측은 구분해야 한다

두 플레이어가 동시에 행동하므로 기본 형태는 `s_(t+1) ~ P(· | s_t, a_t, b_t)`인 2인 Markov game이다. `a_t`는 학습자 행동, `b_t`는 상대 행동이다. 상대 정책 `π_opp`를 고정하면 다음과 같이 학습자 한쪽의 전이를 생각할 수 있다.

`P_opp(s' | s,a) = Σ_b π_opp(b | o_opp(s)) P(s' | s,a,b)`

Self-play에서 상대를 바꾸면 이 전이도 바뀐다. 따라서 일반적인 고정 상대 MDP와 완전히 같은 조건은 아니다. 과거 상대 풀은 이 변화와 전략 망각을 관리하는 방법이다.

또한 아래에서 말하는 10·17·35·70차원은 **정책에 전달하는 관측 `o_t`**다. 엔진의 전체 상태 `s_t`와 같다고 단정하면 안 된다. 애니메이션 타이머, 충돌 이력, 점수, 보상용 누적 변수 등이 관측에서 빠지면 전이·보상·종료를 관측만으로 결정할 수 없을 수 있다. 특히 경기 점수를 입력하지 않는 경기 단위 환경은 동일한 물리 관측에서도 현재 점수에 따라 종료 여부가 달라질 수 있다.

### 확인한 버전

아래 링크와 설명은 다음 커밋에 고정한다. 이후 기본 브랜치가 바뀌어도 조사 대상을 추적할 수 있다.

| 저장소 | 확인 커밋 |
| --- | --- |
| hankluo6/Pikachu-VolleyBall-RL | `f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7` |
| hankluo6/gym-pikachu-volleyball | 상위 프로젝트의 submodule 고정값 `e420d91147670467be5ade744277a4e79dc0f2f1` |
| v-ade-r/Pikachu-Volleyball-AI-RL | `8dfb3ad201c40b76adeb89d8c88e03b0cd158431` |
| helpingstar/pika-zoo | `fc7aa9ca135d2709572f063bd7b4153bbe5a2d51` |
| Lyusungwon/apex_dqn_pytorch | `66e8d396b5ae227c54504797764b76359a5c3728` |
| LucaPalumbo/pikachu-volleyball-RL | `47e6e55197d222232e4e55bb7ef9a0f8764c7d1a` |
| gorisanson/pikachu-volleyball | `6bc096ad9e25137ae27eb536a6eac1d056be7506` |
| DuckLL/pikachu-volleyball | `21e32c13becec2a55fe24082d8720667b894cd76` |

## 2. hankluo6/Pikachu-VolleyBall-RL

### 2.1 MDP 구성

**엔진과 상대.** JavaScript 역공학판을 Python으로 옮긴 Gymnasium 환경을 사용한다. 기본 학습자는 오른쪽 선수이며, 왼쪽은 원작 규칙 AI 또는 별도로 전달한 정책이 제어한다. `step(action, other_action)`을 통해 양쪽 입력을 한 물리 프레임에 적용한다. 기본판·초기 조건을 바꾼 Random판·픽셀 관측판이 구분되어 있다. 공개 결과의 중심은 상태 벡터를 쓰는 Random판이다. [환경 코드][H-env], [엔진 코드][H-engine]

**관측 10차원.** 기본 학습자 관측 순서는 다음과 같다.

`[왼쪽 x,y,vy / 오른쪽 x,y,vy / 공 x,y,vx,vy]`

선수마다 위치 2개와 수직 속도 1개, 공의 위치·속도 4개다. 선수의 점프/다이빙 상태, 눕기 시간, 파워히트 상태 등은 직접 입력하지 않는다. 좌표·속도를 그대로 반환하며 환경 자체의 관측 정규화는 없다. 상대 정책용 `other_obs`는 선수 순서를 바꾸고 `x → 432-x`, 공의 `vx → -vx`로 반전해 같은 정책을 반대편에 사용할 수 있게 한다. 행동도 선수별로 수평 방향을 반전한다. [관측 생성][H-obs], [행동 변환][H-action]

**행동 18개.** 수평 방향 3개 × 수직 방향 3개 × 파워히트 2개의 조합을 단일 이산 행동으로 번호 매긴다. 수직 입력은 점프뿐 아니라 공중 공격 방향에도 관여한다. 따라서 단순히 ‘좌·우·점프·공격’ 4버튼 중 하나를 고르는 문제가 아니다.

**보상과 종료.** 랠리 중에는 0, 상대 코트 낙구는 +1, 자기 코트 낙구는 -1이다. 1,000 step 제한에 걸려도 -1이며, 다음 랠리의 서브는 이전 결과를 반영한다. 이 보상에는 긴 랠리를 무한히 유지하는 행동보다 제한 안에 득점하려는 유인이 포함된다. 해당 버전은 낙구와 시간제한 모두 `terminated=True, truncated=True`를 동시에 반환한다. 일반적인 Gymnasium의 종료/시간제한 분리와 다르므로 그대로 재사용할 때 확인해야 한다. [보상·종료][H-env]

**초기 조건.** 문서는 서브 위치·속도의 무작위화를 설명하지만, 실제 고정 submodule의 Random판은 `ball.x=216`, `ball.y=0`으로 시작하고 다음 정수 속도만 뽑는다.

- `vx ∈ {-20,…,19}`
- `vy ∈ {-10,…,-1}`

즉 이 버전을 ‘공의 x 위치를 매번 균등 무작위로 뽑는다’고 설명하면 부정확하다. [초기화 구현][H-reset]

### 2.2 알고리즘과 모델

**PPO.** Stable-Baselines3 2.0.0의 `PPO("MlpPolicy", …)`를 사용한다. 스크립트가 명시하는 값은 단일 환경, rollout 4,096 step, entropy coefficient 0.001, 목표 2,000만 step이다. 별도 네트워크 구조는 지정하지 않으므로 해당 라이브러리 버전의 기본값을 적용하면 actor `10→64→64→18`, critic `10→64→64→1`의 별도 Tanh MLP다. 공유하는 기본 feature extractor는 학습 가중치가 없는 Flatten이다. [PPO 학습][H-ppo], [SB3 2.0.0 기본 정책][SB3-200]

**PPO self-play.** 학습할 정책 한쪽만 업데이트하고, 상대는 저장한 과거 PPO 정책으로 제어한다. 최대 10개를 보관하고 20,000 step마다 추가하며 10,000 step마다 상대를 바꾼다. 선택은 ‘최신 정책 50% + 전체 풀에서 균등 선택 50%’다. 균등 선택에도 최신 정책이 포함되므로, 풀이 10개면 최신 정책의 총 선택 확률은 55%다. Elo는 초기 1,200, K=16이며 **상대 선택 가중치가 아니라 진행 지표**로 사용한다. [Self-play 구현][H-self]

**ES.** 정책 `10 → 30 → 20 → 18`의 두 은닉층에 Tanh를 사용하고 출력 argmax로 행동을 고른다. 가중치 벡터 `θ`에 Gaussian perturbation을 더한 후보를 평가해 갱신한다. 일반 ES에서는 10개 noise의 ±쌍, 즉 20개 후보를 만들고 후보당 100랠리 평균 보상을 구한다. 보상 순위를 utility로 변환하며, `σ=0.05`, learning rate 0.005, momentum 0.9, 최대 5,000세대, CPU multiprocessing을 사용한다. 상태 전이별 TD/GAE 역전파 대신 **정책 가중치 전체를 탐색**한다. [ES 구현][H-es]

**ES self-play는 별도 방식이다.** PPO처럼 과거 모델 풀을 쓰지 않는다. 같은 `θ`에서 만든 `θ+σε`와 `θ-σε`를 서로 대전시키고, 한쪽 보상과 그 음수를 두 후보의 fitness로 사용한다. 따라서 ‘PPO와 ES 모두 historical self-play’라고 묶으면 안 된다. [ES self-play][H-es-self]

### 2.3 평가는 어떻게 했는가

학습 중 PPO는 10,000 step마다 100에피소드 평가를 하도록 설정되어 있다. 일반 PPO 스크립트는 학습과 평가에 같은 환경 객체를 넘기고, PPO self-play 스크립트는 별도 원작 AI 상대 평가 환경을 만든다. 최종 평가 스크립트의 기본값은 **10,000랠리**, PPO 행동은 deterministic이며 평균·표준편차와 랠리 길이를 계산한다. 두 번째 모델을 지정하면 학습 정책 간 대전도 가능하다. [평가 스크립트][H-eval]

저자가 공개한 원작 규칙 AI 상대 표는 다음과 같다. `±`는 에피소드 return의 표준편차로 읽어야 하며, 여러 학습 seed의 표준편차나 신뢰구간으로 볼 근거는 없다. [공개 결과][H-results]

| 방법 | 공개 평균 return ± 표준편차 | `(평균+1)/2`로 계산한 +1 결과 비율 |
| --- | --- | --- |
| PPO | 0.71 ± 0.70 | 약 85.5% |
| PPO self-play | 0.14 ± 0.99 | 약 57.0% |
| ES | 0.34 ± 0.94 | 약 67.0% |
| ES self-play | -0.38 ± 0.84 | 약 31.0% |
| Random policy | -0.87 ± 0.50 | 약 6.5% |

이 환산은 `r∈{-1,+1}`이고 한 에피소드가 한 랠리이므로 `E[r]=2p(+1)-1`에서 나온다. 평균값이 반올림되어 있으므로 비율도 근삿값이다. -1에는 시간제한도 들어가며, **15점 경기 승률은 아니다.** 본문에 별도로 나온 ‘평균 0.68 ≈ 승률 80%’라는 설명은 정확한 환산과 맞지 않는다. 0.68은 같은 조건에서 약 84%다.

정책 간 대전 표도 공개되어 있지만, 서로 반대 방향의 셀이 정확한 음수가 아니다. 이 표를 좌우·시작 조건까지 맞춘 하나의 대칭적인 payoff matrix로 취급할 수 없다. 저자는 규칙 AI 직접 학습 PPO가 규칙 AI 평가에서 가장 높다고 보고했지만, 이것만으로 다른 상대에도 가장 강하다고 결론 내릴 수는 없다.

### 2.4 배포 모델과 코드의 차이, 특징

공개 ZIP의 `data` JSON에서 다음 값도 확인했다. 저장된 step 수는 체크포인트의 카운터이며 전체 실험 이력을 완전히 입증하는 자료는 아니다. [공개 모델 디렉터리][H-models]

| 모델 파일 | 저장된 num_timesteps | entropy coefficient |
| --- | --- | --- |
| `PPO_for_baseEnv.zip` | 440,000 | 0.001 |
| `PPO_for_randomEnv.zip` | 17,850,000 | 0.001 |
| `PPO_selfplay_for_randomEnv.zip` | 9,880,000 | **0.01** |

세 모델은 learning rate 0.0003, rollout 4,096, batch 64, PPO epochs 10, γ=0.99, GAE λ=0.95를 저장하고 있다. 특히 self-play 배포 모델의 entropy 0.01은 현재 스크립트의 0.001과 다르다. 따라서 공개 모델을 ‘지금 보이는 코드 설정으로 2,000만 step 학습한 모델’이라고 확정하면 안 된다.

이 프로젝트의 장점은 **PPO·ES·self-play 유무를 같은 계열 환경에서 비교하고, 고정 상대 평가까지 제시했다는 점**이다. 다만 다음 구현 사항은 재사용 전 수정·검증 대상이다.

- 10차원 관측이 전체 상태를 담지 않아 엄밀한 Markov 관측이라고 보기 어렵다.
- 종료/시간제한을 동시에 True로 보내는 처리와, 일반 PPO의 학습·평가 환경 공유가 있다.
- `train_es_selfplay.py`는 reset 때 받은 `info['other_obs']`로 상대 행동을 계산하지만 step 결과의 info를 버린다. 정적 코드상 상대는 랠리 중 갱신된 관측을 받지 못한다. 공개 ES self-play 성능을 알고리즘 자체의 한계로만 해석하면 안 되는 이유다.
- 픽셀 학습 스크립트도 있으나, 4프레임을 쌓고 `MlpPolicy`를 사용한다. 아래 Alphachu의 CNN 영상 정책과 같은 설계가 아니다. 픽셀판에 대한 독립적인 결과표는 확인하지 못했다.

## 3. v-ade-r/Pikachu-Volleyball-AI-RL

### 3.1 MDP 구성

**기반은 pika-zoo다.** 아래 순서로 래퍼를 붙인다. 의존성도 이번에 조사한 pika-zoo 커밋에 고정되어 있다. [환경·관측 래퍼][V-env]

`pika-zoo → SimplifyAction → MirrorP2Observation → NormalizeObservation → FrameStack(2)`

- 기본 35차원은 자신 13개, 상대 13개, 공 9개다. 각 변수의 의미는 다음 pika-zoo 절에 정리했다.
- 오른쪽 관측의 x 좌표 5개를 `432-x`로, 선수 다이빙 방향 2개와 공 vx를 부호 반전한다. 양쪽 모두 자신이 왼쪽인 좌표계로 보게 만든다.
- 각 변수의 low/high를 기준으로 min-max 정규화한 뒤, 이전·현재 두 관측을 이어 70차원 float32로 만든다. 학습 래퍼는 clipping하지 않으므로 원시 값이 선언 범위를 벗어나면 [0,1] 밖의 값도 나올 수 있다. 선수 수평 이동 방향도 두 프레임 차이로 추정할 수 있다.
- 행동은 13개다. FRONT/BACK은 실제 좌우가 아니라 네트 방향/후방 방향을 뜻한다.
- 매 경기 학습자 코트를 다시 무작위로 배정하며, 상대 한쪽의 trajectory는 PPO 업데이트에 넣지 않는다.

**보상·종료.** 기본 보상은 매 득점 +1, 실점 -1, 나머지 0이다. 한 랠리 득점 때 바로 에피소드가 끝나는 것이 아니라, 어느 쪽이든 15점을 얻어야 경기 에피소드가 끝난다. 따라서 undiscounted episode return은 경기의 득실점 차다.

초기에 다음 중간 보상을 PPO에 넣기 직전에 더한다.

`r_train = r_point + c(u) × { +0.005 if normalized_ball_x>0.5; -0.002 otherwise }`

실행부 설정에서 update 0~499는 `c=1`, 500부터 799까지 선형 감소, 800부터는 0이다. 주석·함수 기본 인자에 있는 200 update와 달리 **실제 실행부는 warm-up 500, 제거 기간 300 update**다. 공 x 정규화 범위가 [20,432]이므로 조건 `normalized_ball_x>0.5`는 raw x>226에 해당한다. 네트 x=216을 정확히 경계로 한 보상은 아니다. [학습·보상 커리큘럼][V-train]

### 3.2 알고리즘과 리그

**직접 구현한 PPO+GAE.** Actor와 critic은 가중치를 공유하지 않는 별도 `70→256→256` Tanh MLP이며, 각각 13개 logits와 값 1개를 출력한다. categorical sampling, clipped policy objective, advantage 정규화, entropy bonus, gradient clipping을 사용한다. Critic은 코드상 `0.5×MSE`이며, 주석에 나오는 value clipping은 실제 loss에 구현되어 있지 않다. [모델][V-model], [PPO 업데이트][V-update]

| 항목 | 실행부 설정 |
| --- | --- |
| 환경 수 × rollout 길이 | 16 × 256 = 4,096 transitions/update |
| PPO epochs / minibatches | 4 / 8, minibatch 512 |
| learning rate | 2.5e-4에서 선형 감소, 초기값의 10%가 하한 |
| γ / GAE λ / clip | 0.99 / 0.95 / 0.2 |
| entropy coefficient | 0.05 → 0.01 |
| value coefficient / max grad norm | 0.5 / 0.5 |
| 총 update | 10,000, 명목상 40,960,000 transitions |
| warm-up | 초기화된 고정 상대 신경망과 500 update |
| 과거 정책 풀 | 최대 50개, self-play 시작 이후 100 update 간격 추가 |

Warm-up의 ‘random opponent’는 매번 `action_space.sample()` 하는 상대가 아니라 **무작위 초기화한 고정 네트워크에서 행동을 샘플링하는 상대**다.

리그는 현재 정책 복사본과 과거 정책을 혼합한다. 풀 크기 N일 때 최신 복사본의 선택 확률은 `q=min(0.6, 0.3+0.015N)`이고, 나머지 확률에서 과거 정책 i를 `p_i∝1.1-w_i`로 선택한다. `w_i`는 학습자의 해당 상대에 대한 승률 추정값이므로 잘 못 이기는 상대를 더 자주 뽑는 구조다. Elo 선택은 아니다. 상대는 **rollout마다 한 번** 선택·고정되며, 여러 환경을 실제 별도 프로세스로 병렬 실행하는 구조가 아니라 환경 step은 Python 루프에서 순차 실행한다. [리그][V-league], [rollout][V-rollout]

### 3.3 평가 방식과 근거의 범위

두 종류를 구분해야 한다.

1. **학습 중 지표:** 중간 보상을 더하기 전의 실제 득실점 보상을 경기별로 누적한다. 누적값이 양수면 승리이며 최근 100경기 평균 return과 승률을 출력·그래프로 남긴다. 상대가 계속 바뀌므로 고정 상대 성능곡선과는 다르다.
2. **별도 evaluate 함수:** 지정한 상대 가중치에 기본 20경기, 5점 선승으로 대전한다. 앞 절반은 왼쪽, 뒤 절반은 오른쪽이며 양쪽 모두 categorical sampling을 한다. argmax 평가는 아니다. [평가 함수][V-eval]

해당 evaluate 호출 예시는 실행부에서 주석 처리되어 있다. 조사한 README와 저장소에서는 고정 강자 상대의 승률표, 반복 seed 결과, 신뢰구간을 확인하지 못했다. 데스크톱 앱의 ‘Impossible’은 logits argmax를 뜻하는 난이도 이름이며, 무패를 입증하는 지표가 아니다.

### 3.4 특징과 구현상 유의점

**관측 대칭화·역사 상대 리그·보상 제거·ONNX 배포를 한 파이프라인에 연결한 구현**이다. 서로 다른 난이도마다 별도 모델을 학습하는 대신, 한 모델의 action temperature를 3.0/1.5/0.5/0.0으로 바꿔 Easy/Medium/Hard/Impossible을 만든다. [프로젝트 설명][V-readme]

다만 PFSP의 통계 갱신은 엄밀한 상대별 승률 집계와 다르다. 각 rollout 이후 전역 `win_history`의 최근 `n_envs`개 결과 평균이 0.5보다 큰지를 한 개의 Boolean으로 바꾸어 현재 상대의 EMA에 넣는다. 이번 상대와의 완료 경기만 필터링하지 않으며, 경기 도중 rollout 경계에서 상대가 바뀔 수도 있다. 따라서 `w_i`를 ‘상대 i에 대한 정확한 실측 승률’로 해석하기 어렵다. 별도 분리한 고정 평가가 필요한 부분이다. [통계 갱신][V-stats]

Actor/critic 분리의 안정성이나 Tanh의 우월성에 관한 README·주석의 설명은 저자의 설계 동기다. 이 저장소에서 해당 선택을 비교한 ablation 결과까지 제공한 것은 아니다.

관측을 추가 대조한 결과, 학습의 NormalizeObservation은 clipping하지 않지만 배포 앱의 `AIPlayer.normalize()`는 `np.clip(...,0,1)`을 적용한다. 따라서 두 경로의 전처리는 범위 밖 값에서 달라진다. FrameStack의 배열 순서는 `[직전 35개, 현재 35개]`이고 reset 직후에는 `[초기 관측, 초기 관측]`이다. [앱 관측 처리][V-app]

## 4. helpingstar/pika-zoo

### 4.1 MDP / 다중 에이전트 환경 구성

**두 선수 모두 외부에서 제어하는 PettingZoo ParallelEnv**다. `step({'player_1': a1, 'player_2': a2})` 한 번에 양쪽 입력을 적용하고 물리를 한 프레임 진행한다. 역공학 JavaScript판을 Python으로 옮겼으며, 난수는 환경의 NumPy generator를 쓰는 설계다. 컴퓨터 제어 옵션을 켜면 한쪽 또는 양쪽을 원작 AI에 맡길 수도 있다. [환경 구현][P-env], [프로젝트 설명][P-readme]

**35차원 관측은 다음 구성을 그대로 자신/상대 순서로 반환한다.**

| 구간 | 변수 | 차원 |
| --- | --- | --- |
| 자신 | x, y, vy, 다이빙 방향, 누운 시간, 애니메이션 frame, 다음 frame 지연 | 7 |
| 자신 | 보통/점프/점프+파워히트/다이빙/누움의 one-hot | 5 |
| 자신 | 직전 파워히트 키가 눌렸는지 | 1 |
| 상대 | 위와 같은 13개 | 13 |
| 공 | 현재 x,y; 이전 x,y; 전전 x,y; vx,vy; 파워히트 여부 | 9 |
| 합계 | 자신 13 + 상대 13 + 공 9 | 35 |

파워히트 키 이력은 키를 누르고 있는 것과 새로 누른 것을 구별하는 입력 처리에 쓰인다. 단순 위치·속도보다 게임 상태를 더 많이 제공한다는 점이 10차원/17차원 환경과의 차이다. 다만 원시 관측에 점수는 포함하지 않으며 `info['score']`에 별도 제공한다. [관측 코드][P-obs]

**원시 관측은 자동으로 좌우 반전되지 않는다.** 오른쪽에서도 자신을 먼저 배치할 뿐 실제 x 좌표와 속도 부호는 유지한다. NormalizeObservation도 반전을 해주는 래퍼가 아니다. 이것이 v-ade-r가 별도 MirrorP2Observation을 추가한 이유다.

**행동.** 기본 18개는 NOOP, 상하좌우 및 대각 방향, FIRE 조합이다. SimplifyAction을 적용하면 의미가 중복되는 행동을 줄여 13개로 만들고 FRONT/BACK을 양쪽 선수에 맞게 변환한다. [행동 래퍼][P-action]

**보상과 종료.** 득점 프레임에만 +1/-1을 주는 zero-sum이며, 그 외는 양쪽 모두 0이다. 어느 쪽이든 `winning_score`에 도달하면 종료한다. 기본 15점이고 듀스 조건은 없다. 랠리 종료 다음 step에 새 서브 상태로 초기화한 뒤 경기를 계속한다. 서브 방식은 득점자/교대/무작위 중 선택할 수 있다. 원시 환경의 truncation은 항상 False라서 랠리·경기의 시간제한이 필요하면 외부에서 추가해야 한다. [step·서브][P-step]

**확장 래퍼.** NormalizeObservation은 각 변수의 범위로 [0,1] 변환, RewardByBallPosition은 공의 위치를 네 영역으로 나눠 사용자 지정 추가 보상, RewardInNormalState는 기존 보상이 0인 step의 보상을 지정값으로 대체한다. ConvertSingleAgent는 한쪽 관측·보상만 반환하고 반대편에는 무작위 행동을 넣는다. 마지막 래퍼 자체가 self-play를 수행하는 것은 아니다. [래퍼 디렉터리][P-wrappers]

### 4.2 알고리즘·평가·특징

이 프로젝트는 **알고리즘 중립적인 환경 라이브러리**다. PPO·DQN·MAPPO 중 무엇을 쓸지는 사용자가 선택한다. 독립적인 PPO 정책이나 성능표를 이 프로젝트의 결과로 적으면 안 된다. v-ade-r의 PPO는 이 환경 위에 쌓은 별도 프로젝트다.

확인한 테스트는 PettingZoo `parallel_api_test(num_cycles=1_000_000)` 호출과, 양쪽 관측의 자신/상대 구간이 일치하는지 검사하는 코드다. 이는 API 사용 규약과 관측 구성을 검사하는 것으로, **학습 정책의 승률이나 원작 EXE와의 완전한 물리 동일성을 측정하는 평가가 아니다.** 이번 조사에서는 이 테스트를 실행하지 않았다. [API 테스트][P-test], [관측 테스트][P-obs-test]

재사용 시에는 seed 전달을 점검해야 한다. `_seed()`와 NumPy generator는 있지만, 이 버전의 `reset(seed=...)` 본문에서는 전달받은 seed로 `_seed(seed)`를 호출하지 않는다. 따라서 `reset(seed=123)`만으로 재현성이 확보된다고 가정하면 안 된다. [reset][P-reset]

가장 큰 참고 가치는 **양쪽 동시 제어 API, 비교적 상세한 상태 관측, 간단한 보상·관측·행동 래퍼**다.

## 5. Lyusungwon/Alphachu — apex_dqn_pytorch

### 5.1 MDP / 관측·행동·보상

**원작 EXE를 화면과 키보드로 조작한다.** Python으로 물리를 재구현하는 방식이 아니다. Wine으로 실행한 게임을 mss로 캡처하고, Xvfb 가상 화면마다 Actor 프로세스를 둔다. 좌표·속도는 직접 읽지 않는다. [프로젝트 설명][A-readme]

화면을 OpenCV HSV에서 빨강·노랑 범위로 필터링해 마스크를 만든 후 경기장을 잘라 84×129로 축소하고 [-1,1]로 변환한다. 이 마스크 4장을 쌓아 입력하므로 기본 텐서 크기는 `4×84×129`다. 네트 기둥 template matching으로 경기장 위치와 준비 상태를 잡고, 화면 하단 색 마스크로 낙구·승패를 검출한다. 따라서 ‘원본 RGB 전체를 그대로 CNN에 넣는다’는 설명보다 **색 필터로 가공한 영상에서 학습한다**는 설명이 정확하다. [영상 전처리·판정][A-env]

행동은 6개지만 상태에 따라 의미가 바뀐다. [Actor의 행동표][A-actor]

| 번호 | 지상으로 판정할 때 | 공중으로 판정할 때 |
| --- | --- | --- |
| 0 | 제자리 | 제자리 |
| 1 | 왼쪽 | 왼쪽+파워히트 |
| 2 | 오른쪽 | 오른쪽+파워히트 |
| 3 | 점프 | 위+파워히트 |
| 4 | 왼쪽+파워히트 | 파워히트 |
| 5 | 오른쪽+파워히트 | 아래+파워히트 |

지상/공중 판정도 영상 마스크의 휴리스틱을 사용한다. 따라서 동일한 Q 출력 번호가 항상 같은 키 조합을 뜻하지 않는다. 키 입력 함수는 수평 키를 유지하거나 짧게 점프·파워히트를 누르는 매크로를 실행한다.

기본 `frame_time=0.2`초이므로 명목 행동 결정 주기는 약 5Hz다. EXE의 물리 프레임과 정확히 1:1로 동기화한 환경 step이 아니며, 처리 시간이 기준을 넘으면 timing error를 발생시킨다. `frame>2000`도 정상적인 truncation 대신 예외를 발생시키는 보호 조건이다.

랠리 중 보상은 0, 화면 판정으로 이기면 +1, 지면 -1이다. 한 랠리를 terminal transition으로 저장하고 다음 랠리를 다시 감지한다. 전체 경기는 점수 차 `자기 점수-컴퓨터 점수`로 집계한다. 이미지 관측은 전체 상태를 볼 수 없고 판정·타이밍에도 의존하므로 POMDP 성격이 강하다. [경험 수집·보상][A-round]

### 5.2 알고리즘

**Ape-X를 바탕으로 만든 분산 off-policy DQN 구현**이다. 여러 Actor가 서로 다른 epsilon으로 경험을 모으고, 별도 GPU Learner가 경험 재생으로 Q함수를 학습한다. 경험·모델 동기화는 파일을 통해 수행하며 README 예시는 Actor 10개다. 양쪽을 학습시키는 self-play가 아니라 원작 컴퓨터 AI 상대 학습이다.

- **CNN + Dueling head:** Conv 32(8×8,stride4) → 64(4×4,stride2) → 64(3×3,stride1). 이후 V와 A에 각각 512차원 FC를 두고 `Q(s,a)=V(s)+A(s,a)-mean_a A(s,a)`로 합친다. [모델][A-model]
- **Double DQN:** 다음 행동은 online network의 argmax로 고르고 그 값은 target network로 계산한다. 코드의 target은 `y=r+0.99 Q_target(s',argmax_a Q_online(s',a))`이며 terminal에서는 `y=r`다. **코드상 1-step target**이므로 논문의 다른 구성까지 자동으로 구현됐다고 가정하면 안 된다. [Learner][A-learner]
- **Prioritized replay:** `p_i∝(|TD_i|+1e-6)^0.7`, importance weight의 β는 0.4에서 시작해 1.0까지 증가한다. Learner replay 30,000, Actor replay 기본 3,000, batch 256, Adam learning rate 1e-4, target 복사 주기 1,500 update다.
- **탐색:** Actor는 epsilon-greedy이며 직전 랠리 승패에 따라 epsilon/wepsilon 중 하나를 쓴다. Actor별 epsilon 차이는 실행 인자로 배정하는 방식이다.

### 5.3 평가와 특징

`actor.py --test`는 epsilon과 wepsilon을 둘 다 0으로 하고 학습 데이터 저장을 중단한다. 즉 학습한 Q의 argmax로 실제 EXE를 플레이하는 평가 모드다. 로그는 랠리 보상, 랠리 길이, Q값, 경기 전체 점수 차 등을 남긴다.

공개 자료에는 대전 영상과 초기 7일의 0.99 smoothing 학습 곡선이 있다. 하지만 고정 횟수의 독립 테스트 승률, 여러 seed, 신뢰구간, 다양한 상대에 대한 결과표는 확인하지 못했다. 영상과 학습 그래프만으로 특정 승률을 산출할 수는 없다. [결과 설명][A-readme]

이 프로젝트의 특징은 **게임 소스 없이도 실제 실행 파일에서 영상 관측과 분산 수집으로 학습했다는 것**이다. 반면 화면 위치·색·타이밍·실행 환경 설정에 민감하고 상태 벡터 환경보다 수집 비용이 크다. PPO와의 성능 차이를 알고리즘 차이만으로 해석하기 어렵다.

## 6. LucaPalumbo/pikachu-volleyball-RL

### 6.1 MDP 구성

Python으로 옮긴 게임 물리 위에 Gymnasium `PikaVolleyEnv`를 만든다. 학습자는 오른쪽이고 `original_algo=True`이면 왼쪽은 원작 규칙 AI다. `step(action, opponent_action)`에 별도 정책의 행동도 넣을 수 있다. 물리는 한 프레임씩 진행한다. [환경][L-env]

**관측 17차원:**

`[P1(x,y,vy,state,dive_dir,lying_time), P2(동일 6개), ball(x,y,vx,vy,isPowerHit)]`

선수 state는 one-hot이 아닌 정수이며, 환경 자체는 관측을 정규화하지 않는다. 기본 반환 순서는 언제나 P1→P2→공이다. 왼쪽 정책으로 사용할 때는 `RLModel.predict`가 선수 순서 교환, x 반전, 공 vx 반전, 수평 행동 반전을 수행한다. [정책 래퍼][L-model]

**행동은 MultiDiscrete([3,3,2])**다. `(x_action-1,y_action-1,power_action)`으로 변환하므로 가능한 조합은 18개지만, 18-category 하나의 categorical policy와는 다르게 수평·수직·파워히트 세 categorical 출력으로 분해한다.

**초기 조건과 종료.** 일반 reset에서는 공 x, 공 vx(-10~10), 양쪽 선수 x를 무작위화한다. `match=True`에서는 그 무작위화를 생략해 서브부터 경기한다. 에피소드는 낙구 시 terminated, 2,000 step 시 truncated다. `self.np_random`을 생성하지만 초기 위치와 속도는 Python 전역 `random`을 사용하므로 env seed만으로 초기 조건이 모두 고정된다고 볼 수 없다.

### 6.2 보상 설계

이 프로젝트는 **승패 외에 여러 전술·위치 중간 보상을 강하게 넣는다.** 오른쪽 학습자 기준이며, 조건이 겹치면 아래 항목들이 합산된다. [보상 함수][L-reward]

| 조건 | 보상 |
| --- | --- |
| 상대 낙구 / 자기 낙구 | +70 / -70 |
| 공이 자기 쪽에서 상대 쪽으로 네트를 통과 | +14 |
| 위 통과가 파워히트 상태 | 추가 +1 |
| 선수의 충돌 플래그가 True | `+5c`; 이후 `c←0.8c` |
| 충돌 프레임에 파워히트 입력 | +1 |
| 파워히트 입력 없이 지상에서 충돌 | +1 |
| 점프+파워히트 상태의 아래 입력 충돌, x<270 | +3 |
| 같은 조건, x>270 | -7 |
| 점프+파워히트 상태 충돌, x≥378, 수평 입력 및 수직 중립 | +3 |
| 코드의 다이빙 위치·방향 조건 충족 | +2 |
| 파워히트 입력 | -0.2/step |
| 위 입력 | -0.3/step |
| 공이 자기 코트에 있고 수평 거리가 전 step보다 감소 | +0.1 |
| 공이 자기 코트에 있고 선수 y가 공 y보다 작음, 즉 공보다 위 | -1 |
| 매 step의 자기 코트 중앙 이탈 | `-|player_x-324|/324` |

`c`는 reset과 상대 코트로 네트를 넘기는 순간 1로 돌아간다. 따라서 단순히 같은 편에서 접촉만 반복하는 보상은 감쇠시키는 설계다. 다이빙 조건은 `ball_x-player_x>108 && dive_dir==-1` 또는 `<-108 && dive_dir==1`일 때 적용한다. 코드 주석의 ‘공 쪽으로 다이빙’이라는 표현보다 실제 부호 조건을 확인하는 편이 안전하다.

**엄밀한 관측 Markov성에도 영향이 있다.** `c`는 보상에 쓰이지만 17차원 관측에 없다. 동일한 위치·속도·state에서도 이전 접촉 횟수에 따라 다음 충돌 보상이 다를 수 있다. 선수 애니메이션 frame/지연 같은 전이용 변수도 관측에 없으므로, 17차원을 엔진 전체 MDP 상태와 동일시하면 안 된다.

### 6.3 알고리즘과 모델

SB3 PPO를 상속한 `RLModel`을 사용한다. 알고리즘을 바꾼 부분보다는 반대편 추론을 위한 관측·행동 변환이 주요 추가 기능이다.

- `train.py`: 원작 AI 상대 환경에서 기존 `ppo_pikavolley_iter`를 불러와 50,000 step씩 100블록 추가 학습하도록 되어 있다. fresh training이 기본 실행 경로가 아니다. 작성된 policy_kwargs도 이 load 호출에는 전달되지 않는다. [일반 학습][L-train]
- `train_selfplay.py`: 별도 왼쪽 정책을 초기화하고 오른쪽 정책을 학습한다. 30,000 step씩 100블록이며, i가 5의 배수이고 0이 아닐 때 현재 학습자 가중치를 상대에게 복사한다. 이후 갱신 간격은 대략 150,000 요청 step이다. 과거 정책 풀·PFSP·Elo는 없다. [Self-play 학습][L-self]
- 정책 MLP는 `17→64→128→64→32`, value MLP는 `17→64→64→64`로 설정되어 있다. 활성화는 사용 중인 SB3 2.7.0 기본값인 Tanh이며, MultiDiscrete action head의 출력은 3+3+2=8 logits다. [SB3 2.7.0 기본 정책][SB3-270]

브라우저 서버가 실제로 읽는 `src/AI/ppo_pikavolley_iter.zip`의 JSON에는 3,072,000 step, learning rate 0.0003, n_steps 2,048, batch 64, epochs 10, γ=0.99, λ=0.95, entropy 0, clip 0.2, 위 net_arch가 저장되어 있다. `model/good.zip`도 같은 카운터·설정이고, `model/defensive.zip`은 2,826,240 step이다. 공개 파일만으로 각 모델이 어떤 보상 버전·상대 이력을 거쳤는지 모두 확인할 수는 없다. [배포 모델][L-checkpoint]

### 6.4 평가 방식과 특징

학습 로그는 `ep_rew_mean`, `ep_len_mean`, PPO loss 등을 보여준다. 이 return에는 +14 네트 통과, 접촉, 위치 및 행동 벌점이 모두 섞이므로 **평균 return=승률 또는 득실점 차가 아니다.** 로그 마지막 부분에는 total_timesteps 3,072,000, ep_rew_mean 32가 있지만, 이것으로 승률을 환산할 수 없다. [공개 학습 로그][L-log]

평가·시연 코드에는 원작 AI와 한 랠리를 플레이하는 함수, 두 모델 간 한 랠리 시연, 점수를 따로 누적하는 `play_match`가 있다. `play_match`의 함수 기본값은 15점이지만 파일의 실제 실행부는 `max_score=5`를 전달하며 양쪽 모두 stochastic prediction을 쓴다. `play_episode` 시연은 deterministic이다. `play_match`는 `match=True`를 사용하므로 학습의 무작위 초기 조건과도 다르다. 다수 독립 경기의 승률·신뢰구간을 집계하는 표준 평가 루프는 확인하지 못했다. [대전 코드][L-play]

가장 큰 특징은 **Python 학습 → WebSocket 추론 서버 → JavaScript 브라우저 게임**의 연결이다. 브라우저가 17개 상태를 보내면 서버가 왼쪽·오른쪽 정책을 호출해 방향·파워히트를 반환한다. ONNX를 브라우저에서 직접 실행하는 방식은 아니다. [서버][L-server]

재사용 전 반전 구현을 확인해야 한다. `RLModel.predict`는 다이빙 방향을 `-direction`이 아닌 `1-direction`으로 바꾼다. 원래 방향이 -1/0/+1이면 2/1/0이 되어 올바른 부호 반전과 다르다. 따라서 좌우 대칭이 완성됐다고 가정하면 안 된다. 보상 설계는 참고할 만하지만, 각 항목의 효과를 검증한 ablation 자료는 확인하지 못했다.

## 7. gorisanson/pikachu-volleyball

**RL 프로젝트들에 환경을 제공한 원천 구현**이다. 원작 Windows 게임의 물리와 컴퓨터 AI를 역공학하여 JavaScript로 구현하고 PixiJS로 렌더링한다. [프로젝트 설명][G-readme]

1. **MDP 구성:** Gym/PettingZoo MDP를 별도로 정의하지 않는다. `PikaPhysics.runEngineForNextFrame(userInputArray)`가 양쪽 선수의 입력을 받아 다음 물리 프레임을 만든다. 관측 벡터 선택, reward, 에피소드 truncation은 이를 감싸는 RL 환경의 책임이다.
2. **알고리즘:** 학습된 neural policy가 아니다. 원작 AI는 공의 예상 낙하지점과 파워히트 후 낙하지점을 계산하고, 선수 위치·상대 상황·난수에 따라 이동·점프·공격 입력을 고르는 규칙 기반 제어다. [물리·원작 AI][G-physics]
3. **평가:** RL 알고리즘의 반복 seed 승률을 보고하는 저장소가 아니다. 역공학한 게임을 실행할 수 있게 만든 것이 산출물이다. 원작 AI가 Python RL 프로젝트들의 고정 상대 역할을 한다.
4. **특징:** 내부 물리 상태와 프레임 전이를 직접 사용할 수 있어 화면 캡처 없이 headless 학습 환경을 만들 수 있다. 원작 기반이라는 사실과 모든 상황에서 EXE와 완전히 같다는 검증 주장은 구분해야 한다. README도 관전 AI 대전에 원작의 시간제한을 두지 않은 차이를 명시한다.

## 8. DuckLL/pikachu-volleyball

**gorisanson 엔진에 강화된 규칙 AI를 얹은 프로젝트**다. 게임에서 ‘AI’라고 부르지만 공개 PPO/DQN 학습 정책은 아니다. [프로젝트 설명][D-readme]

1. **MDP 구성:** 외부 에이전트용 관측·보상을 정한 RL 환경이 없다. 엔진 내부 선수·공 상태를 읽고, 예측 궤적·서브 단계·수비 옵션 등 AI 내부 상태를 유지한다. 학습 상대나 평가 상대를 만들려면 이 입력 생성기를 환경에 연결해야 한다.
2. **알고리즘:** 공 궤적과 공격 후보를 예측하고, 상대의 도달 가능성, 블로킹·수비·다이빙·서브 기술을 규칙으로 판단한다. 예측용 물리 계산을 사용하지만 이것을 MCTS나 학습 알고리즘으로 부를 근거는 없다. [AI 구현][D-physics]
3. **평가:** README는 AI-vs-AI smoke test와 회귀 테스트, 각 AI로 기록한 replay의 프레임별 재생 검사를 설명한다. 이들은 동작·재생 일관성 검사이며 RL 학습 성능표가 아니다. 조사 범위에서 다른 공개 RL 모델들과 seed·횟수를 맞춘 비교 결과표는 확인하지 못했다.
4. **특징:** 다양한 AI 버전과 서브·수비·딜레이 옵션을 제공하므로, 한 가지 원작 AI만 평가할 때보다 여러 전술에 대한 일반화를 확인할 수 있는 상대다. 설정이 달라지면 평가 상대도 달라진다.

현재 **우리 저장소가 정의한** DuckLL 13설정은 DuckLL 8.0의 L0~L10과 L10+serve, L8+serve다. 이것은 DuckLL 프로젝트가 13개의 RL 모델을 학습했다는 뜻도, AI 엔진 13개 버전이라는 뜻도 아니다. 우리의 15점 경기 평가와 원작 AI 10,000랠리 결과를 같은 승률로 비교하면 안 된다. 구체적인 side/serve/timeout 조건은 [우리 환경 문서](../mdp/pikachu_volleyball.md)의 평가 절을 기준으로 한다.

## 9. 이미지 입력을 제외한 관측 변수 대조

인덱스는 모두 **0부터 시작**한다. 아래 4개 프로젝트의 상태 벡터 경로를 대조했으며, hankluo6의 별도 pixel 경로와 Alphachu는 제외했다. gorisanson·DuckLL은 RL 정책용 고정 observation vector를 정의한 프로젝트가 아니므로 이 표에 넣지 않았다.

관측의 Markov 충분성, 선수/공 vx의 차이, 제거 가능한 변수와 좌우 비대칭은 [별도 분석·엔진 진단](pikachu_volleyball_observation_analysis.md)에 정리했다.

| 항목 | hankluo6 | pika-zoo | v-ade-r | LucaPalumbo |
| --- | --- | --- | --- | --- |
| 최종 입력 차원 | 10 | 35 | 70 | 17 |
| 선수당 기본 변수 | x,y,vy | x,y,vy,다이빙 방향,누운 시간,frame,frame 지연 | pika-zoo와 동일 | x,y,vy,state,다이빙 방향,누운 시간 |
| 선수 state | 없음 | 5-way one-hot | 5-way one-hot × 2프레임 | 정수 1개 |
| 직전 파워히트 키 상태 | 없음 | 선수마다 1개 | 선수마다 1개 × 2프레임 | 없음 |
| 공 위치·속도 | x,y,vx,vy | x,y,vx,vy | 동일 × 2프레임 | x,y,vx,vy |
| 공 이전 위치 | 없음 | 직전·전전 x,y | 동일 × 2프레임 | 없음 |
| 공 파워히트 여부 | 없음 | 있음 | 있음 × 2프레임 | 있음 |
| 점수·남은 시간 | 없음 | 관측에는 없음 | 없음 | 없음 |
| 별도 관측 정규화 | 없음 | 선택 래퍼 | min-max 적용 | 없음 |
| 전체 관측 frame stack | 없음 | 없음 | 2프레임 | 없음 |

### 9.1 hankluo6: 10차원

| 인덱스 | 내용 |
| --- | --- |
| 0,1,2 | 왼쪽 선수 x,y,vy |
| 3,4,5 | 오른쪽 선수 x,y,vy |
| 6,7,8,9 | 공 x,y,vx,vy |

기본 학습자가 오른쪽이므로 기본 순서는 **상대→자신→공**이다. `other_obs`에서는 선수 순서를 바꾸고 x와 공 vx를 반전하여 왼쪽 상대 정책도 같은 구조를 사용할 수 있게 한다. state·다이빙 방향·시간 변수는 없다. [실제 배열 생성][H-obs]

### 9.2 pika-zoo: 35차원

| 자신 인덱스 | 상대 인덱스 | 변수 | 선언 low/high |
| --- | --- | --- | --- |
| 0 | 13 | x | 32 / 400 |
| 1 | 14 | y | 108 / 244 |
| 2 | 15 | vy | -15 / 16 |
| 3 | 16 | 다이빙 방향 | -1 / 1 |
| 4 | 17 | 누워 있는 상태의 남은 시간 | -2 / 3 |
| 5 | 18 | 애니메이션 frame 번호 | 0 / 4 |
| 6 | 19 | 다음 frame까지 지연 | 0 / 4 |
| 7~11 | 20~24 | state one-hot: 보통, 점프, 점프+파워히트, 다이빙, 누움 | 각각 0 / 1 |
| 12 | 25 | 직전 파워히트 키 눌림 여부 | 0 / 1 |

| 인덱스 | 공 변수 | 선언 low/high |
| --- | --- | --- |
| 26,27 | 현재 x,y | x: 20 / 432, y: 0 / 252 |
| 28,29 | 직전 x,y | x: 0 / 432, y: 0 / 252 |
| 30,31 | 전전 x,y | x: 0 / 432, y: 0 / 252 |
| 32 | vx | -20 / 20 |
| 33 | vy | -124 / 124 |
| 34 | 파워히트 상태 | 0 / 1 |

선수 x 범위는 양쪽이 공유하는 Box 범위다. 실제 코트는 왼쪽 x=32~184, 오른쪽 x=248~400으로 구분된다. 공 vy 범위는 README가 저자의 관찰값으로 설명하므로 엄밀한 도달 가능 범위 보장으로 취급하지 않는다. 기본 배열은 `[자신13, 상대13, 공9]`이고 좌우 좌표를 반전하지 않는다. 선택적 NormalizeObservation은 `z_i=(o_i-low_i)/(high_i-low_i)`이며 clipping하지 않는다. [관측·범위 선언][P-env], [범위 설명][P-readme]

### 9.3 v-ade-r: 70차원

위 pika-zoo 35개 변수를 그대로 사용하되 다음 전처리를 적용한다.

1. 오른쪽 선수의 관측에서 인덱스 0,13,26,28,30의 x를 `432-x`로 바꾼다.
2. 인덱스 3,16,32의 다이빙 방향과 공 vx는 부호를 반전한다.
3. 위 low/high로 min-max 정규화한다.
4. `[직전35, 현재35]`를 연결한다. 따라서 현재 공 x는 최종 인덱스 61이다.

학습 및 ONNX 입력의 최종 dtype은 float32다. reset에서는 초기 관측 두 개를 복제한다. 공의 과거 위치가 이미 기본 관측에 있지만, 전체 관측 stack은 선수의 이전 위치·state도 추가로 제공한다. 서로 다른 70개 독립 변수를 측정하는 설계는 아니다. [학습 관측 파이프라인][V-env]

### 9.4 LucaPalumbo: 17차원

| 왼쪽 인덱스 | 오른쪽 인덱스 | 선수 변수 |
| --- | --- | --- |
| 0 | 6 | x |
| 1 | 7 | y |
| 2 | 8 | vy |
| 3 | 9 | state 정수 |
| 4 | 10 | 다이빙 방향 |
| 5 | 11 | 누운 시간 |

인덱스 12~16은 `[공 x,y,vx,vy,isPowerHit]`다. 기본 배열은 왼쪽→오른쪽→공이며, 기본 학습자는 오른쪽이다. float32 원시 값으로 반환하고 별도 관측 정규화나 frame stack은 없다. 반대편 추론에서 관측 변환을 수행하지만, 다이빙 방향을 `1-direction`으로 바꾸는 구현상 문제는 6.4절을 참조한다. [환경 배열 생성][L-env], [반대편 변환][L-model]

## 10. 목적별로 무엇을 참고할 것인가

아래는 공개 구현을 읽고 내린 설계상 판단이며, 실제 정책 강도 순위가 아니다.

| 목적 | 우선 참고 | 이유 |
| --- | --- | --- |
| PPO·ES·self-play 유무의 차이 파악 | hankluo6 | 같은 환경 계열의 비교와 고정 상대 결과가 있음. 다만 ES self-play 관측 갱신 등은 점검 필요 |
| 상대 풀·대칭 관측·보상 커리큘럼 설계 | v-ade-r | 선택 확률과 shaping 제거가 코드로 명시됨. 상대별 통계와 독립 평가 강화 필요 |
| 다중 에이전트 API와 환경 모듈화 | pika-zoo | 양쪽 동시 제어, 35개 관측 정의, 행동·보상 래퍼 제공 |
| 소스 없는 실제 게임의 영상 학습 | Alphachu | 화면 검출, 매크로 행동, 분산 수집, PER/Dueling/Double DQN 연결 |
| 전술 보상과 웹게임 연동 | LucaPalumbo | 상세한 보상 항목과 Python WebSocket 추론 경로. 반전·seed·보상 변수는 점검 필요 |
| 물리 기반 환경과 원작 AI | gorisanson | 엔진 상태와 한 프레임 전이를 직접 사용할 수 있음 |
| 고정 강자·다양한 전술 상대 평가 | DuckLL | 옵션·버전을 명시해 상대 다양성과 일반화를 검사할 수 있음 |

공개 프로젝트를 공정하게 비교하려면 최소한 **엔진 버전, 랠리/경기 단위, 초기 상태·서브, 좌우 배정, 정책 sampling/argmax, 상대·옵션, 시간초과 처리, 보상과 성능 지표**를 맞춰야 한다. 맞출 수 없는 항목은 조건 차이로 표시해야 한다. 현재 공개 자료만으로 ‘이 프로젝트가 피카츄 배구에서 가장 강하다’는 순위를 정할 근거는 부족하다.

## 출처

학습 상대의 초기화, snapshot 추가·선택·교체 주기와 통계 귀속 문제는 [학습 상대·self-play·정책 풀 상세 분석](pikachu_volleyball_training_opponents.md)에 별도로 정리했다.

아래는 설명에 사용한 커밋 고정 원문이다. README의 설계 설명, 실행 코드, 공개 결과·모델 메타데이터를 구분하여 사용했다.

[H-env]: https://github.com/hankluo6/gym-pikachu-volleyball/blob/e420d91147670467be5ade744277a4e79dc0f2f1/gym_pikachu_volleyball/envs/pikachu_volleyball.py
[H-engine]: https://github.com/hankluo6/gym-pikachu-volleyball/blob/e420d91147670467be5ade744277a4e79dc0f2f1/gym_pikachu_volleyball/envs/engine.py
[H-obs]: https://github.com/hankluo6/gym-pikachu-volleyball/blob/e420d91147670467be5ade744277a4e79dc0f2f1/gym_pikachu_volleyball/envs/engine.py#L234-L265
[H-action]: https://github.com/hankluo6/gym-pikachu-volleyball/blob/e420d91147670467be5ade744277a4e79dc0f2f1/gym_pikachu_volleyball/envs/common.py
[H-reset]: https://github.com/hankluo6/gym-pikachu-volleyball/blob/e420d91147670467be5ade744277a4e79dc0f2f1/gym_pikachu_volleyball/envs/engine.py#L480-L495
[H-ppo]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/scripts/train_ppo.py
[H-self]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/scripts/train_ppo_selfplay.py
[H-es]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/scripts/train_es.py
[H-es-self]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/scripts/train_es_selfplay.py
[H-eval]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/scripts/eval_ppo.py
[H-results]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/TRAINING.md
[H-models]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/tree/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/models
[V-env]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L49-L157
[V-model]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L179-L224
[V-league]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L230-L291
[V-rollout]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L392-L483
[V-update]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L485-L580
[V-train]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L582-L716
[V-stats]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L693-L697
[V-eval]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L718-L752
[V-readme]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/README.md
[V-app]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/app.py#L90-L123
[P-env]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/pikazoo/env/pikazoo_env.py
[P-obs]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/pikazoo/env/pikazoo_env.py#L576-L623
[P-action]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/pikazoo/wrappers/simplify_action.py
[P-step]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/pikazoo/env/pikazoo_env.py#L175-L248
[P-reset]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/pikazoo/env/pikazoo_env.py#L149-L173
[P-readme]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/README.md
[P-wrappers]: https://github.com/helpingstar/pika-zoo/tree/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/pikazoo/wrappers
[P-test]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/tests/test_parallel_api.py
[P-obs-test]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/tests/env/test_env.py
[A-readme]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/README.md
[A-env]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/environment.py
[A-actor]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/actor.py#L44-L84
[A-round]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/actor.py#L194-L268
[A-model]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/model.py
[A-learner]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/learner.py
[L-env]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/environment.py
[L-reward]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/environment.py#L115-L215
[L-model]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/rl_model.py
[L-train]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/train.py
[L-self]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/train_selfplay.py
[L-checkpoint]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/ppo_pikavolley_iter.zip
[L-log]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/train_log.txt
[L-play]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/selfPlay.py
[L-server]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/webSocketServer.py
[G-readme]: https://github.com/gorisanson/pikachu-volleyball/blob/6bc096ad9e25137ae27eb536a6eac1d056be7506/README.md
[G-physics]: https://github.com/gorisanson/pikachu-volleyball/blob/6bc096ad9e25137ae27eb536a6eac1d056be7506/src/resources/js/physics.js
[D-readme]: https://github.com/DuckLL/pikachu-volleyball/blob/21e32c13becec2a55fe24082d8720667b894cd76/README.md
[D-physics]: https://github.com/DuckLL/pikachu-volleyball/blob/21e32c13becec2a55fe24082d8720667b894cd76/src/resources/js/physics.js
[SB3-200]: https://github.com/DLR-RM/stable-baselines3/blob/v2.0.0/stable_baselines3/common/policies.py#L385-L446
[SB3-270]: https://github.com/DLR-RM/stable-baselines3/blob/v2.7.0/stable_baselines3/common/policies.py#L407-L456
