# 피카츄 배구 공개 프로젝트의 학습 상대와 self-play 분석

확인일: 2026-10-17. [프로젝트 목록](pikachu_volleyball_public_projects.md)의 공개 실행 코드를 기준으로 분석했다. README의 설명보다 실제 호출 경로와 기본 실행 인자를 우선했다. 아래 설정은 해당 커밋의 **공개 스크립트 설정**이며, 배포 모델이 정확히 이 절차로 학습되었다는 인증은 아니다. 이번 작업에서는 모델을 학습하거나 공개 학습 결과를 재현하지 않았다.

관측 축소 재검토는 [관측 분석 문서의 7절](pikachu_volleyball_observation_analysis.md#7-현재-canonicalside-규약에서의-20차원-재검토)에 보관했다. 현재 canonical 좌표·행동 반전 규약에서는 side가 필요하고, 20차원 그대로의 사용은 부적절하다. 23차원/31차원은 추가 검증할 후보이며 실제 입력은 계속 36차원이다.

## 1. 전체 비교

| 프로젝트·실행 경로 | 학습 상대 | 과거 정책 풀 | 상대 선택·교체 | 실제로 학습되는 정책 |
| --- | --- | --- | --- | --- |
| hankluo6 일반 PPO·ES | 이식된 원작 규칙 AI | 없음 | 같은 AI 프로그램을 계속 사용 | 오른쪽 정책; ES는 후보 가중치 평가 |
| hankluo6 PPO self-play | 자신의 과거 PPO 정책 | 최근 10개 | 20,000 환경 step마다 저장, 10,000 step마다 상대 재선택 | 오른쪽 PPO 한 개; 상대는 동결 |
| hankluo6 ES self-play | 같은 세대의 +noise/-noise 후보 | 없음 | 세대마다 10개 후보 쌍을 대전 | 후보 fitness로 중심 가중치 갱신 |
| v-ade-r PPO | 초기 무작위 네트워크 → 현재 복사본·과거 정책 | 최대 50개, FIFO | 100 PPO update마다 추가, rollout마다 하나 선택 | 좌우를 번갈아 맡는 PPO 한 개; 상대는 동결 |
| helpingstar/pika-zoo | 외부에서 지정; 단일 에이전트 래퍼는 무작위 행동 | 환경 자체에는 없음 | 사용자가 구현 | 환경 라이브러리이며 학습 정책 없음 |
| LucaPalumbo 일반 PPO | 이식된 원작 규칙 AI | 없음 | 같은 AI 프로그램을 계속 사용 | 오른쪽 PPO 한 개 |
| LucaPalumbo PPO self-play | 초기 별도 무작위 정책 → 주기적으로 복사한 최신 정책 하나 | 없음 | 첫 복사 후 5개 학습 블록마다 덮어쓰기 | 오른쪽 PPO 한 개; 왼쪽은 동결 |
| Alphachu / Ape-X DQN | 실제 EXE의 컴퓨터 AI | 없음 | 상대 AI는 그대로, Actor의 수집 정책만 갱신 | 중앙 Learner의 DQN 한 개 |

여기서 ‘고정 AI’는 **코드가 고정된 규칙 기반 상대**라는 뜻이다. AI 내부 무작위성이나 게임 상태 때문에 행동이 달라질 수 있다. ‘동결 정책’은 상대 네트워크에 optimizer update를 하지 않는다는 뜻이며, 행동을 확률적으로 샘플링할 수도 있다.

또한 상대 정책 풀과 replay buffer는 다르다. 전자는 대전할 상대의 가중치를 보관하고, 후자는 학습에 다시 쓸 과거 transition을 보관한다. Actor가 여러 개라는 사실만으로 self-play가 되지는 않는다.

## 2. hankluo6/Pikachu-VolleyBall-RL

확인 커밋: `f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7`. 환경은 프로젝트가 참조하는 submodule 커밋 `e420d91147670467be5ade744277a4e79dc0f2f1`을 확인했다.

### 2.1 일반 PPO·ES: 원작 AI에 대한 학습

`train_ppo.py`와 `train_es.py`는 `PikachuVolleyballRandom-v0`를 만들고 `env.step(action)`으로 오른쪽 정책만 제어한다. 환경은 `other_action`이 생략되면 왼쪽에 대해 `let_computer_decide_user_input(player_id=0)`을 호출한다. 따라서 생성 인자의 computer flag 이름만 보고 상대를 추정하면 안 된다. 이 환경의 명시적인 step 분기가 상대 AI를 결정한다. [PPO 코드][H-ppo], [ES 코드][H-es], [환경 step][H-env]

- 일반 PPO: 학습자는 하나이며 원작 AI의 파라미터를 학습하지 않는다. 과거 상대 저장·선택·교체가 없다.
- 일반 ES: 세대마다 noise 10개의 ±쌍, 총 20개 후보를 만든다. 후보당 원작 AI와 100랠리를 진행하고 평균 보상의 순위로 중심 가중치를 갱신한다. 후보 population은 **학습할 정책의 탐색 집합**이며 상대 정책 풀이 아니다.
- Random 환경에서는 공의 초기 속도를 바꾸며 한 랠리 단위로 대전한다. 15점 경기를 연속 진행하는 리그와는 조건이 다르다.

원작 AI와만 학습하므로 그 상대의 약점을 이용하는 방향으로 최적화할 수 있다. 다른 학습 정책이나 DuckLL에 대한 일반화는 별도 평가가 필요하다. 이는 구조에서 추론되는 한계이며 이 문서에서 새 승률 실험을 한 결과는 아니다.

### 2.2 PPO self-play: 최근 10개를 사용하는 historical self-play

실제 순서는 다음과 같다. [전체 구현][H-self]

1. 학습 시작 callback에서 **학습 전 모델을 step 0 snapshot**으로 저장하고 즉시 상대에 연결한다. 원작 AI를 상대로 일정 기간 선행 학습하는 warm-up은 없다.
2. 학습자는 오른쪽에서 PPO로 갱신된다. 왼쪽 상대는 snapshot을 `PPO.load()`로 불러온 별도 모델이며 `deterministic=True`로 행동한다.
3. 20,000 환경 step마다 현재 모델을 저장한다. 최근 10개의 경로를 `deque(maxlen=10)`에 유지하므로 오래된 항목은 선택 대상에서 밀려난다. 저장 기준에 승률·Elo threshold는 없다.
4. 10,000 환경 step마다 상대를 다시 고른다. 최신 snapshot을 직접 고르는 분기 50%, 전체 snapshot에서 균등 추출하는 분기 50%다.

풀 크기가 N이면 최신 snapshot의 총 확률은 다음과 같다.

```text
P(최신 저장본) = 0.5 + 0.5/N
P(특정 과거 저장본) = 0.5/N
```

N=10이면 최신 55%, 나머지 과거 정책은 각각 5%다. ‘최신’은 매 프레임 갱신되는 현재 학습자가 아니라 **가장 최근에 저장한 동결 snapshot**이다. 초기 N=1에서는 같은 초기 snapshot을 100% 선택한다.

상대 교체 callback은 환경 step 수를 기준으로 실행된다. 랠리 종료까지 미루는 처리가 없으므로 **진행 중인 랠리에서도 상대가 바뀔 수 있다.**

Elo는 1,200에서 시작하며 K=16으로 갱신한다. 하지만 샘플링은 위의 최신·균등 혼합이고 **Elo를 선택 확률에 사용하지 않는다.** Elo 갱신에서 reward가 정확히 1이 아니면 0으로 취급하므로 timeout 등을 별도 무승부로 처리하는 Elo도 아니다.

### 2.3 ES self-play: 같은 세대의 두 후보를 대전

각 noise ε에 대해 `θ+σε`와 `θ-σε`를 만들고 서로 100랠리를 대전한다. 한쪽 평균 보상 r과 -r을 두 후보의 fitness로 넣고, 10쌍의 순위로 θ를 갱신한다. 과거 θ들의 풀·Elo·오래된 상대 재방문은 없다. 진행 상황을 출력할 때는 perturbation 없는 중심 정책을 원작 AI와 대전시킨다. [ES self-play][H-es-self]

**구현상의 중요한 제한:** reset의 `info['other_obs']`로 상대 행동을 계산하지만 `env.step()`의 새 info를 버린다.

```python
s, info = env.reset()
while True:
    other_a = get_action(p_other, info['other_obs'])
    s, r, done, _, _ = env.step(a, other_a)
```

따라서 공개 코드 그대로라면 상대는 랠리 내내 reset 관측을 받고, argmax 정책이므로 같은 action을 반복해서 출력한다. 의도는 후보 간 self-play지만 실제 구현을 정상적인 양쪽 반응형 self-play로 간주할 수 없다. 공개 ES self-play 결과를 알고리즘의 성능만으로 해석하기 어렵다.

### 2.4 학습 상대와 평가 상대

PPO self-play의 EvalCallback은 별도 Random 환경에서 **원작 AI 상대**로 10,000 step마다 100랠리를 평가한다. 학습 상대 풀의 승률과 다른 지표다. 일반 PPO 스크립트는 평가에도 같은 환경 객체를 넘기므로 환경 분리 측면의 검토 대상이다. 최종 공개 비교에는 원작 AI 상대 결과와 정책 간 대전이 있지만, 그것을 DuckLL 성능으로 바꿔 읽을 수 없다. [평가 코드][H-eval], [공개 결과][H-results]

## 3. v-ade-r/Pikachu-Volleyball-AI-RL

확인 커밋: `8dfb3ad201c40b76adeb89d8c88e03b0cd158431`. 공개 실행부는 16환경 × 환경당 256 step = update당 4,096 transition, 총 10,000 PPO update를 지정한다. 경기는 15점 선취다. [실행 코드][V-main]

### 3.1 Warm-up의 상대

실제 호출은 `warmup_updates=500`이다. 이 기간에는 **처음 한 번 무작위 초기화한 네트워크**를 상대에 사용하고 그 출력 Categorical 분포에서 행동을 샘플링한다. 매 행동을 action space에서 균등 추출하거나 상대 네트워크를 매번 재초기화하는 방식은 아니다. 500 × 4,096 = 2,048,000 transition의 준비 단계다. 원작 AI나 DuckLL을 상대로 시작하지 않는다. [학습 루프][V-train]

이후 self-play를 시작할 때 현재 학습자 가중치를 첫 리그 항목으로 넣는다. 즉 초기 풀은 warm-up을 거친 정책 하나다.

### 3.2 풀 구성과 보관

- 최대 50개 항목을 유지한다. 항목마다 가중치의 deep copy, `win_rate=0.5`, `games_played=0`을 저장한다.
- self-play 시작 후 100 update 간격으로 현재 정책을 추가한다. 기본 실행에서 간격은 409,600 transition이다.
- 50개를 넘으면 가장 오래된 항목을 제거한다. 성능이 좋은 정책만 승격하는 조건은 없다.
- 모든 항목은 한 학습자의 과거 버전이다. 여러 독립 학습자·exploiter·수작업 강자 정책이 들어가는 풀은 아니다.
- 모델 파일을 디스크에 저장하는 `save_every=1000`과 상대 풀 추가 주기 100 update는 다르다. 저장 함수는 리그 상태도 함께 보관하고 load는 이를 복구할 수 있다. [리그][V-league], [저장·복구][V-save]

### 3.3 상대 선택 확률

풀 크기 N에 대해:

```text
q = min(0.6, 0.3 + 0.015*N)
확률 q: 현재 학습자 가중치를 상대 모델에 복사
확률 1-q: 과거 항목 i를 p_i ∝ 1.1 - w_i 로 선택
w_i: 학습자가 상대 i를 이긴 비율의 추정값
```

q는 N=1일 때 31.5%, N=10일 때 45%, N≥20일 때 60%다. 소스 주석의 대략적인 ‘작은 풀 30%’보다 이 수식이 실제 동작이다. 학습자의 승률 추정값이 낮은 상대에 더 큰 가중치를 부여한다. 예를 들어 w=0.1과 0.9인 두 항목의 정규화 전 가중치는 1.0과 0.2여서 전자가 5배다. Elo 기반 선택은 아니다. [선택 함수][V-league]

### 3.4 선택 시점과 양쪽의 학습

rollout 시작 때 상대를 한 번 선택하고 **16개 환경 모두가 같은 상대 가중치**를 사용한다. 환경별로 다른 상대를 고르는 방식이 아니다. 256 step 동안 상대 가중치는 고정되고, 다음 rollout에서 다시 선택한다. 15점 경기가 rollout보다 길면 경기 도중 상대가 바뀔 수 있다. [수집 코드][V-rollout]

학습자는 경기 종료 후 좌우를 무작위로 다시 배정받는다. 상대도 자기 관측으로 행동하며 양쪽 모두 확률적으로 행동을 샘플링한다. PPO buffer에는 학습자가 맡은 쪽의 transition만 저장한다. 상대 네트워크를 동시에 역전파로 학습시키거나 양쪽 trajectory를 모두 한 buffer에 넣지는 않는다.

### 3.5 ‘PFSP’ 설명을 그대로 받아들이기 어려운 부분

코드는 이를 PFSP 리그로 설명하며, 과거의 어려운 상대를 재방문한다는 방향은 구현되어 있다. 그러나 상대별 승률 통계에는 다음 문제가 있다. [통계 호출][V-stats]

1. 경기 종료 시 승패를 **상대 ID 없는 전역 `win_history`**에 넣는다.
2. update 끝에 최근 최대 16개 승패의 평균이 0.5를 넘는지만 하나의 Boolean으로 바꾼다.
3. 그 Boolean 하나로 이번에 선택된 상대의 통계를 한 번 갱신한다. 해당 rollout에 새로 끝난 경기가 없어도 이전 승패를 재사용할 수 있다.
4. `games_played`도 이 통계 갱신마다 1 증가한다. 실제 해당 상대와 끝낸 경기 수와 일치하지 않는다. EMA 계수는 `max(0.1, 1/games_played)`다.

또한 상대를 인덱스로 선택한 **뒤에** 새 snapshot을 추가한다. 풀이 가득 찬 상태에서 추가로 맨 앞 항목을 제거하면 인덱스가 이동하므로, 그 update의 통계를 다른 항목에 기록할 수 있다. 선택된 가중치로 대전하는 것과 결과를 올바른 항목에 귀속하는 것은 별개의 문제다.

따라서 ‘정확한 상대별 실측 승률을 사용하는 PFSP’보다는 **승률 기반 우선순위 선택을 의도한 구현이며, 통계 귀속을 보완해야 한다**고 평가하는 것이 적절하다. 여러 학습자와 exploiter를 운영하는 완전한 AlphaStar 리그로 해석할 근거도 없다.

### 3.6 평가

`evaluate(opponent_weights, n_games=20, winning_score=5)`는 지정한 상대와 좌우 절반씩 대전하는 별도 함수다. 하지만 기본 학습 실행부에서 호출하지 않고 마지막 예시도 주석 처리되어 있다. 학습 로그의 최근 경기 승률은 상대가 계속 달라지는 **학습 분포의 지표**이며, 고정된 원작 AI나 DuckLL benchmark 점수로 해석할 수 없다. [평가 함수][V-eval]

## 4. helpingstar/pika-zoo

확인 커밋: `fc7aa9ca135d2709572f063bd7b4153bbe5a2d51`.

이 프로젝트는 두 플레이어를 외부에서 제어하도록 만든 **PettingZoo 환경**이다. `raw_env`의 기본 computer flag는 양쪽 모두 False이며, 호출자가 두 agent의 action을 제공한다. self-play에 사용할 수 있지만 환경 자체가 학습 알고리즘·snapshot 저장·상대 선택 리그를 실행하지는 않는다. [환경][P-env]

`ConvertSingleAgent`는 한쪽만 학습자 API로 노출하고 반대쪽에 `action_space.sample()`을 넣는다. 기본 설정에서는 실제 무작위 행동 상대다. 단, 환경 생성 시 반대편 `is_computer=True`를 설정했다면 물리 함수가 규칙 AI 입력으로 덮어쓰므로 실제 상대는 원작 AI가 된다. 래퍼와 computer flag를 함께 확인해야 한다. [단일 agent 래퍼][P-single], [AI 입력 처리][P-physics]

정리하면 이 저장소에 ‘학습된 상대 풀 〇개’라는 수치를 붙일 수 없다. v-ade-r가 이 환경 위에 별도의 리그를 얹은 것이다. 환경 테스트의 AI 대전이나 API 검사는 학습된 모델의 성능 평가가 아니다.

## 5. LucaPalumbo/pikachu-volleyball-RL

확인 커밋: `47e6e55197d222232e4e55bb7ef9a0f8764c7d1a`.

### 5.1 일반 학습 경로

`train.py`는 `PikaVolleyEnv(original_algo=True)`로 왼쪽 원작 AI와 오른쪽 PPO를 대전시킨다. 공개 코드의 활성 경로는 `RLModel.load("ppo_pikavolley_iter", ...)`이므로 **기존 모델을 불러와 이어 학습**한다. 50,000 요청 step × 100블록이며 상대 풀은 없다. 새 모델 생성 코드는 주석 처리되어 있다. [일반 학습][L-train], [환경][L-env]

### 5.2 Self-play 경로: 상대 한 개를 주기적으로 덮어쓰기

`train_selfplay.py`는 왼쪽 상대와 오른쪽 학습자를 각각 새로 초기화한다. 상대를 원작 AI로 설정하지 않으며, 초기 상대는 학습자와 별개로 생성한 무작위 초기 네트워크다. [학습 스크립트][L-self]

`SelfPlayEnv.step()`에서 왼쪽 상대는 현재 환경 관측을 받아 `predict(..., deterministic=True)`로 행동한다. optimizer로 갱신되는 것은 오른쪽 학습자뿐이다. [상대 호출][L-wrapper]

```python
for i in range(100):
    model.learn(total_timesteps=30_000, reset_num_timesteps=False)
    if i % 5 == 0 and i != 0:
        opponent_model.set_parameters(model.get_parameters())
```

첫 상대 복사는 i=5의 학습이 끝난 뒤이므로 **6블록, 요청량 180,000 step 뒤**다. 이후에는 5블록마다, 요청량 150,000 step 간격으로 같은 상대 객체를 덮어쓴다. SB3는 rollout 단위로 수집하므로 실제 transition 수는 요청량을 넘을 수 있다. 예를 들어 rollout 2,048인 설정에서는 한 블록이 30,720 step으로 반올림되어 첫 복사 184,320, 이후 간격 153,600이 된다.

- 상대 slot은 하나다. 오래된 여러 정책을 보관해 다시 고르는 풀이 없다.
- 복사 기준은 블록 수이며 승률·Elo·best-model 승격이 아니다.
- 고정된 오른쪽 학습자가 왼쪽 역할의 상대를 만난다. 왼쪽 관측·행동은 `RLModel.predict()`가 반전한다.
- 좌우 반전에는 diving direction을 `1-d`로 바꾸는 구현이 있어, 이 프로젝트의 self-play를 재사용할 때는 관측 반전의 정확성도 검토해야 한다. [모델 wrapper][L-model]

한 명의 상대가 장기간 고정되므로 그 상대에 적응하기 쉽지만, 덮어쓴 과거 상대를 다시 만나지 못한다. 따라서 과거 전략을 잊는 현상이나 전략 순환을 과거 풀로 제어하는 구조는 없다. 이는 구조적 차이이며 실제 발생률을 새로 측정한 것은 아니다.

### 5.3 대전 시연과 학습의 구별

`selfPlay.py`는 저장 모델을 양쪽 역할로 불러와 대전하는 실행 코드이며 학습 루프가 아니다. WebSocket 서버의 사람 대전도 저장된 정책의 추론 연결이다. ‘AI끼리 대전하는 화면’이나 파일명이 selfPlay라는 사실만으로 상대 풀이 있다고 판단하면 안 된다. 별도 고정 상대 suite를 이용한 대규모 독립 평가를 이 코드에서 확인하지 못했다. [대전 실행][L-play], [서버][L-server]

## 6. Alphachu / Ape-X DQN — 이미지 프로젝트 보충

관측 비교에서는 이미지 프로젝트를 제외했지만, 학습 상대 구성 비교를 위해 간단히 남긴다. 확인 커밋은 `66e8d396b5ae227c54504797764b76359a5c3728`이다.

여러 가상 화면의 실제 `pika.exe`에서 **오른쪽 학습 정책 대 원작 컴퓨터 AI**의 경험을 수집한다. README는 Actor 10개 예시와 서로 다른 epsilon 설정을 안내한다. Actor는 학습할 정책의 여러 수집 복사본이지, 학습자와 대전하는 서로 다른 상대들이 아니다. [설명][A-readme], [입력 제어][A-control]

중앙 Learner가 경험 replay에서 DQN을 갱신하고 가중치를 파일에 저장한다. Actor는 전체 경기 종료로 처리되는 시점에 경험을 내보내고 새 가중치를 읽는다. 기본값에서는 Learner가 100 update마다 Actor 하나의 경험을 순환해서 읽고, 10 Actor 기준 1,000 update마다 모델 파일을 갱신한다. target network 갱신 주기 1,500 update도 **학습 안정화를 위한 DQN 내부 동기화**이며 상대 교체가 아니다. [Actor 실행][A-actor], [Learner 실행][A-learner]

`--test`는 탐색 epsilon과 wepsilon을 0으로 바꿔 동일한 게임의 컴퓨터 AI와 대전한다. self-play·과거 상대 풀·Elo·PFSP는 없다. replay buffer의 ‘과거 경험’과 historical opponent pool의 ‘과거 상대 정책’을 구별해야 한다.

## 7. 원작 AI와 DuckLL의 역할

- **원작 규칙 AI:** hankluo6 일반 PPO·ES, Luca 일반 PPO, Alphachu의 학습 상대다. 엔진 이식판과 실제 EXE의 조건은 동일하다고 가정할 수 없다.
- **DuckLL:** 강화된 규칙 기반 AI이며, 위 프로젝트들의 확인한 학습 경로에 DuckLL을 상대 풀로 넣는 구현은 없다. 현재 우리 프로젝트에서는 별도 13설정 평가 상대다.
- **사람:** 웹 데모·WebSocket 대전 기능은 학습 상대 수집·온라인 파라미터 갱신의 근거가 아니다. 이번에 확인한 경로에서 사람과의 대전 데이터를 학습에 넣는 파이프라인은 확인하지 못했다.

## 8. 현재 우리 구현과 비교

이 절은 외부 레퍼런스가 아니라 현재 로컬 코드의 사실을 정리한 것이다. 외부 프로젝트를 분석하며 새로 도입한 설정은 아니다. [상대 풀](../../envs/pikachu_volleyball/opponents.py), [환경](../../envs/pikachu_volleyball/env.py), [설정](../../configs/games/pikachu_volleyball_env.json), [학습 연결](../../training/extensions.py)

| 항목 | 현재 기본 설정 |
| --- | --- |
| 학습 대상 | 하나의 공유 정책; 학습자 쪽 transition만 사용, 좌우 역할 교대 |
| 초기 상대 구성 | iteration 0의 학습 전 정책을 첫 snapshot으로 연결; 별도 warm-up 없음 |
| 풀 | 최근 snapshot 8개를 유지; 여기에 최신 snapshot도 포함 |
| snapshot 주기 | PPO update 20회마다 동결 CPU 복사본 추가 |
| 상대 선택 | 원작 AI 20%, 최신 snapshot 20%, 과거 snapshot 60% |
| 과거 선택 범위 | 최신을 제외한 나머지에서 균등 선택; 8개가 차면 과거 7개 |
| 시작 시 예외 | 과거가 없으면 과거 분기도 최신으로 fallback하므로 원작 20%·초기 snapshot 80% |
| 상대 고정 단위 | 각 환경의 랠리 reset에서 선택하고 해당 랠리 동안 유지 |
| 상대의 행동 | 신경망 상대는 확률적으로 sampling; 동결 모델에 gradient update 없음 |
| 승률 활용 | Elo·승률 우선순위 선택 없음 |
| DuckLL | 학습 풀에 포함하지 않고 별도 평가에 사용 |
| 저장·복구 | 현재 체크포인트에 상대 풀의 전체 가중치 이력을 저장하는 구현은 없음 |

`latest`는 현재 learner를 매 step 복사한 정책이 아니라 마지막 snapshot이다. 풀에서 밀려난 snapshot을 이미 상대 객체로 잡고 있는 진행 중 랠리는 그 객체를 계속 사용한다. 이 점에서 10,000 step마다 즉시 교체하는 hank나 rollout마다 교체하는 v-ade-r와 다르다.

현재 구조는 ‘고정 AI를 일부 섞은, 최근 정책의 균등 historical self-play’다. v-ade-r의 승률 기반 상대 선택이나 Luca의 단일 상대 덮어쓰기와 동일하지 않다. 이 구성의 성능 우열은 같은 엔진·시작 상태·평가 suite에서 대조 실험해야 판단할 수 있으며, 이번 분석에서는 학습을 새로 시작하지 않았다.

## 9. 비교에서 얻을 수 있는 결론

학습 상대의 다양성을 직접 제공하는 것은 hank의 PPO 풀과 v-ade-r의 리그다. Luca의 self-play는 최신 상대 하나를 따라가며, hank ES의 candidate population이나 Alphachu의 Actor·replay는 상대 정책 풀과 역할이 다르다. pika-zoo는 이러한 설계를 얹을 수 있는 환경이다.

구현을 참고한다면 함께 보아야 할 것은 **어떤 정책을 남기는지, 언제 상대를 바꾸는지, 상대별 결과를 정확히 기록하는지, 고정 평가 상대를 분리하는지**다. 특히 ‘PFSP’, ‘self-play’, ‘분산’이라는 이름만으로 학습 상대의 다양성이나 평가 신뢰도를 판단할 수 없다. 이 비교는 공개 코드의 구성 분석이며 최강 정책 순위를 제시하는 실험이 아니다.

## 10. 환경의 최대 step과 시간초과 처리

아래 제한은 학습 전체의 `total_timesteps`, PPO의 rollout 길이 `n_steps`, 상대 snapshot 주기와 구별해야 한다. 확인한 공개 코드·README에서는 1,000/2,000이라는 수치를 선택한 비교 실험이나 이론적 도출 근거를 찾지 못했다. 따라서 이를 검증된 최적 horizon으로 해석하지 않는다.

| 환경 | 제한과 적용 단위 | 제한 도달 시 처리 |
| --- | --- | --- |
| hankluo6 PPO·ES·각 self-play | 호출부에서 `limited_timestep=1000`, 한 랠리. 한 step은 물리 1프레임이며 표시 기준 25 FPS로 환산하면 40초 | 학습자 reward=-1, `terminated=True`와 `truncated=True`를 동시에 반환. 같은 프레임에 낙구해도 시간제한 조건이 보상에서 우선 |
| pika-zoo | 기본 환경에 step 시간제한 없음. 기본 15점 선취 경기 | 점수 조건에서 termination; truncation은 항상 False |
| v-ade-r | 위 pika-zoo에 별도 시간제한을 추가하지 않음. 학습은 15점, 별도 evaluate 함수는 기본 5점 | `n_steps=256`은 rollout 수집 길이. 여기서 경기를 reset하지 않고 다음 rollout으로 이어가며 마지막 상태 value로 bootstrap |
| LucaPalumbo 일반·self-play | `max_steps=2000`, 한 랠리. 한 step은 `runEngineForNextFrame()` 한 번 | 낙구는 termination, 2,000 step 이상은 truncation. timeout 자체의 별도 패배 보상은 없고 해당 step의 shaping 보상을 반환 |
| Alphachu | 한 랠리의 수집 루프에서 `frame>2000` 검사. 기본 의사결정 간격은 약 0.2초 | 정상 종료가 아니라 `ValueError('Loop bug')`로 실행 중단. 물리 2,000프레임 제한과 다름; 2,000회 결정은 명목상 약 400초 |
| 현재 우리 학습 | `max_rally_frames=1800`, 한 랠리. 25 FPS 기준 명목 72초 | 아직 낙구하지 않았다면 학습자 -1의 task terminal. truncation으로 처리하지 않음 |
| 현재 우리 DuckLL 경기 평가 | `eval_max_steps=1800`, 경기 전체가 아닌 각 랠리의 제한 | 넘으면 해당 경기를 미완료 timeout으로 기록. 가상 득점을 만들지 않고 승률 분모에는 포함 |

근거: [hank 환경][H-env] 및 [학습 호출][H-ppo], [pika-zoo 종료][P-env], [v-ade-r 수집][V-rollout], [Luca 환경][L-env], [Alphachu 수집 루프][A-round], [우리 과제 정의](../mdp/pikachu_volleyball.md).

우리의 1,800도 원작 규칙이나 위 프로젝트에서 그대로 가져온 값이 아니라 무한 랠리를 제한하기 위해 구현에서 정한 값이다. 이 값의 최적성을 검증한 horizon 비교 실험은 이 문서의 근거에 포함하지 않는다. 특히 timeout을 패배로 정의하는 hank·우리 환경과, 외부 시간 절단으로 표시하는 Luca는 같은 숫자를 쓰더라도 다른 학습 과제를 만들 수 있다.

## 코드 출처

[H-ppo]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/scripts/train_ppo.py
[H-es]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/scripts/train_es.py
[H-env]: https://github.com/hankluo6/gym-pikachu-volleyball/blob/e420d91147670467be5ade744277a4e79dc0f2f1/gym_pikachu_volleyball/envs/pikachu_volleyball.py#L45-L59
[H-self]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/scripts/train_ppo_selfplay.py
[H-es-self]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/scripts/train_es_selfplay.py#L42-L73
[H-eval]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/scripts/eval_ppo.py
[H-results]: https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/f3ccbeb2d397e9427b4456d63f0ad414cb0e7fb7/TRAINING.md
[V-main]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L978-L1008
[V-train]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L582-L716
[V-league]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L230-L291
[V-save]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L754-L810
[V-rollout]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L392-L483
[V-stats]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L647-L697
[V-eval]: https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/8dfb3ad201c40b76adeb89d8c88e03b0cd158431/train.py#L718-L752
[P-env]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/pikazoo/env/pikazoo_env.py
[P-single]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/pikazoo/wrappers/convert_single_agent.py
[P-physics]: https://github.com/helpingstar/pika-zoo/blob/fc7aa9ca135d2709572f063bd7b4153bbe5a2d51/pikazoo/env/physics.py#L438-L457
[L-train]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/train.py
[L-env]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/environment.py
[L-self]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/train_selfplay.py
[L-wrapper]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/SelfPlayEnv.py
[L-model]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/rl_model.py
[L-play]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/selfPlay.py
[L-server]: https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/47e6e55197d222232e4e55bb7ef9a0f8764c7d1a/src/AI/webSocketServer.py
[A-readme]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/README.md
[A-control]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/control.py
[A-actor]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/actor.py#L172-L192
[A-round]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/actor.py#L194-L268
[A-learner]: https://github.com/Lyusungwon/apex_dqn_pytorch/blob/66e8d396b5ae227c54504797764b76359a5c3728/learner.py#L152-L221
