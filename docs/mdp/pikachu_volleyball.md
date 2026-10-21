# 피카츄배구 학습 환경

`games/pikachu_volleyball/`은 원본 JavaScript와 Node 실행을,
`envs/pikachu_volleyball/`은 관측·행동·보상·에피소드·상대 정책을 담당한다.
학습기는 기존 PPO와 shared actor/critic MLP를 재사용한다.

## DuckLL 경기 상태를 유지하는 학습

`opponent=duckll13`, `duckll_match_training=true`는 15점 경기 동안 상대 설정과
학습자 코트를 고정하고, 각 득점 후 원본 `initializeForNewRound()`로 다음 랠리를
시작한다. 선수·봇 객체와 물리/AI 난수 스트림을 유지하며 득점자가 다음 서브를 한다.
15점 선승 또는 시간초과 후에만 새 경기와 상대를 선택하고 코트를 교대한다.
시작 서브는 경기별 설정에 따라 교대한다. 기본값 false는 기존 단일 랠리 방식이다.

PPO 에피소드 경계는 여전히 **매 랠리**다. 득점 +1, 실점 -1, 시간초과 -1,
진행 0이며 terminal=true로 GAE를 끊고 다음 랠리로 bootstrap하지 않는다.
`final_obs`는 득점 직후 상태, `obs`는 다음 랠리/경기 초기 상태다.
경기 점수는 환경이 관리하며 관측 36차원, 행동 18개, 정규화와 ReLU는 유지한다.
커리큘럼 승률은 랠리 단위로 기록하지만 상대 재선택은 경기 경계에서만 한다.
평가는 기존 원본 15점 경기 규칙을 그대로 사용한다.

변경 근거: 고정 체크포인트 19,660,800의 L4 진단에서 선수 객체를 유지한 4개
왼쪽 경기는 모두 패배했고, 난수 스트림과 공을 유지한 채 선수 객체만 랠리마다
재구성한 진단에서는 4개 모두 승리했다. 오른쪽은 양쪽 조건 모두 패배했다.
이는 해당 표본의 상태 분포 차이 증거이며, 수정 후 성능 개선은 별도 검증해야 한다.
전체 경기와 이어지는 학습 랠리의 관측은 동일 행동으로 프레임 단위 일치 검증한다.

`duckll_sampling=curriculum_rehearsal`은 기존 65% 현재 단계·25% 과거 복습·10%
전체 상대 비율과 단계 진입 조건을 유지한다. 단, 과거 복습을 균등 추출하는 대신
프로필별 양쪽 최근 학습 승률 중 작은 값 `w`로 가중치 `0.05+(1-w)^2`를 계산해
추출한다. 기록이 없는 코트는 승률 0으로 취급한다. 이미 배웠다가 약해진 코트를
복습하되 모든 과거 설정의 확률은 양수다. 평가 결과나 held-out seed는 사용하지 않는다.

## 좌우 출력 헤드를 분리한 PPO 옵션

`model=pikachu_side_heads`는 다음 구조다. 좌우를 canonical left로 반전한
35개 정규화 특징만 공유 은닉층에 입력한다. 실제 코트 태그는 은닉층에 넣지 않는다.

```text
35 -> Linear(512) -> ReLU -> Linear(512) -> ReLU
                                         ├─ policy: left18 / right18
                                         └─ value:  left1  / right1
physical court --------------------------> select one policy and one value
```

기존 환경·rollout 인터페이스는 35개 특징+코트 태그의 36열을 전달하지만,
첫 Linear의 입력은 정확히 35차원이다. `forward`는 선택된 18개 logit만 반환한다.
Categorical 분포는 18행동이며, 사용하지 않는 코트의 18개 출력을 softmax에 섞지 않는다.
GAE는 해당 코트의 V를 사용한다. ReLU, 관측 정규화, 기존 행동 반전은 유지한다.

이 모델은 공통 표현을 학습하면서 최종 정책·가치 출력에서 좌우 충돌을 줄이는
가설을 시험한다. 원본 비대칭과 기존 좌우 성적 차이 때문에 시도할 근거가 있지만,
공유 은닉층의 gradient 간섭과 부분 관측 문제까지 제거하지는 않는다.
512x2 기준 파라미터는 300,582개로 기존 291,347개보다 약3.2% 많다.
별도 모델 식별자로 저장하므로 기존 checkpoint의 구조를 바꾸지 않는다.

사용자 요청에 따라 현재 실행은 유지하고 다음 fresh 실험에 이 모델을 사용한다.
`measurements/pikachu_pending_experiment.json`에 다음 설정을 기록했다.
현재 실험과 비교할 때 모델 외 lr·환경·복습·보상·평가·5천만 상한은 유지한다.
`measurements/pikachu_side_heads_test.log`: 7 tests, 5.424s, OK.

## 실행과 모델

```powershell
python -m flashgame_rl fetch-pikachu
python -m games.pikachu_volleyball.prepare
```

`prepare`는 32개 환경의 임의 행동 처리량, 원본 해시, 프로세스 정리,
모델 구조와 해결된 설정을 확인한다. optimizer를 생성하거나 학습하지 않는다.
검증용 PPO 업데이트는 단위/통합 테스트에서 별도로 실행하고 임시 모델을 폐기한다.

준비된 기준 모델은 아래와 같다. 기존 프로젝트의 **ReLU**를 그대로 사용한다.
정책과 가치 함수는 두 은닉층을 공유한다. LayerNorm은 기본 off다.

```text
36 -> Linear(128) -> ReLU -> Linear(128) -> ReLU
                                          ├─ Linear(18): policy logits
                                          └─ Linear(1): value
```

학습을 시작할 때 사용할 명령이며, 준비 과정에서 이 명령은 자동 실행하지 않는다.
총 학습량은 예시다. 학습 전 출력되는 전체 설정을 기준으로 해석한다.

```powershell
python -m flashgame_rl train --game pikachu-volleyball --algorithm ppo --env-config configs/games/pikachu_volleyball_env.json --num-envs 32 --num-steps 128 --num-minibatches 4 --update-epochs 4 --hidden-size 128 --learning-rate 0.00025 --gamma 0.99 --eval-interval 100 --seed 1 --device cpu --total-timesteps 10000000
python -m flashgame_rl evaluate runs/pikachu-volleyball/<run>/final.pt --output evaluation.json
```

Node.js가 PATH에 있어야 한다. 다른 위치의 실행 파일은 `FLASHGAME_NODE`로 지정할 수 있다.
게임용 npm 패키지, 브라우저, PixiJS, 화면 캡처는 필요 없다.
원본은 commit `6bc096ad9e25137ae27eb536a6eac1d056be7506`에 고정되어 있으며,
각 런타임 생성 시 두 파일의 SHA-256을 확인한다.
원본 코드 자체는 Git/wheel에 배포하지 않고 `fetch-pikachu`로 내려받는다.
다운로드한 코드의 해시도 학습 실행의 source provenance에 포함된다.

## 관측: 36차원, 자기 코트를 왼쪽으로 통일하고 실제 side 유지

자신을 먼저, 상대를 다음에 배치한다. 왼쪽 선수는 그대로 두고, 오른쪽 선수의
관측은 고정 스케일 변환 전에 다음과 같이 반전한다.

- x 좌표 0,13,26,28,30: `432-x` (공의 과거 위치도 포함)
- 다이빙 방향 3,16과 공 vx 32: 부호 반전
- y, vy, 상태·시간·키 이력: 그대로

따라서 양쪽 모두 자신이 왼쪽 코트에 있는 관측을 받는다.
마지막 `side`는 자신의 실제 코트가 왼쪽이면 -1, 오른쪽이면 +1이다.
서로 다른 두 정책을 강제하지 않고 하나의 조건부 정책/가치 함수를 학습한다.
학습자, frozen 상대, 원작 AI 평가와 DuckLL 평가에 같은 관측 변환을 적용한다.

| 인덱스 | 자신 상태 | 상대 인덱스 | 고정 정규화 low / high |
|---|---|---|---|
| 0 | x | 13 | 32 / 400 |
| 1 | y | 14 | 108 / 244 |
| 2 | y 속도 | 15 | -16 / 16 |
| 3 | 다이빙 방향 | 16 | -1 / 1 |
| 4 | 누운 상태 남은 프레임 | 17 | -2 / 3 |
| 5 | 애니메이션 프레임 | 18 | 0 / 4 |
| 6 | 다음 애니메이션까지 지연 | 19 | 0 / 5 |
| 7~11 | normal/jumping/power hitting/diving/lying down one-hot | 20~24 | 0 / 1 |
| 12 | 직전 강타 키가 눌려 있었는지 | 25 | 0 / 1 |

| 인덱스 | 공 상태 | 고정 정규화 low / high |
|---|---|---|
| 26, 27 | 현재 x, y | x:20/432, y:0/252 |
| 28, 29 | 1프레임 전 x, y | x:0/432, y:0/252 |
| 30, 31 | 2프레임 전 x, y | x:0/432, y:0/252 |
| 32 | x 속도 | -20 / 20 |
| 33 | y 속도 | -256 / 256 |
| 34 | 강타 상태 여부 | 0 / 1 |
| 35 | 자신의 실제 코트 | -1 또는 +1 그대로 |

반전을 마친 첫 35개는 `2*(canonical-low)/(high-low)-1`로 변환한다. 범위를 학습 중 갱신하지 않고
evaluation에서도 같은 값을 사용한다. y 속도의 ±256은 보수적인 **정규화 척도**이며
수학적으로 증명한 게임 범위가 아니다. 범위 밖 값은 자르지 않고 유지한다.
특히 실제 오른쪽 벽 x=432는 반전하면 x=0이므로 공 x의 기준 low=20보다 작을 수 있다.
따라서 관측 공간은 무한 Box이고 모든 값이 반드시 [-1,1]에 있지는 않는다.

이 36개는 영상/기존 RL 환경과 비교하기 위한 compact 관측이다.
원본의 공 충돌 latch, 모든 애니메이션 내부 변수, 랠리 경과 시간 등을 모두
포함하는 완전 상태라고 주장하지 않는다. 부분 관측으로 인한 문제가 보이면
관측 확장 또는 recurrent model은 별도 비교 실험으로 다룬다.

원본 공의 벽 반사는 `next_x < 20 || next_x > 432`다. 대칭 반사를 가정하지 않는다.
반전 관측에 실제 side를 함께 주므로 서로 다른 좌우 전이를 구별할 수 있다.
원래 물리 시뮬레이터는 실제 좌표에서 실행하고, 관측과 정책 행동만 변환한다.
좌우별 평가를 유지하며, 지속적인 한쪽 성능 저하가 확인되면 그때 별도 정책이나
좌우별 head와 비교한다. side가 있다는 것만으로 간섭이 없어지는 것은 아니다.

이 입출력 규약은 `policy_frame=canonical_left_v1`으로 환경 설정과 checkpoint에 저장한다.
이 값이 없는 이전 절대 좌표 모델은 같은 36차원이라도 의미가 다르므로 평가 로더가 거부한다.
해당 가중치를 새 입력·행동 규약으로 자동 변환하지 않는다.

## 행동과 프레임 순서

정책 행동은 **자기 코트가 왼쪽인 좌표계**의 18개다. 번호는 pika-zoo와 같은 순서다.
RIGHT는 양쪽 모두 네트 쪽, LEFT는 자기 코트 뒤쪽을 뜻한다.

| 번호 | 행동 | 번호 | 행동 |
|---|---|---|---|
| 0 | NOOP | 1 | FIRE |
| 2 | UP | 3 | RIGHT |
| 4 | LEFT | 5 | DOWN |
| 6 | UPRIGHT | 7 | UPLEFT |
| 8 | DOWNRIGHT | 9 | DOWNLEFT |
| 10 | UPFIRE | 11 | RIGHTFIRE |
| 12 | LEFTFIRE | 13 | DOWNFIRE |
| 14 | UPRIGHTFIRE | 15 | UPLEFTFIRE |
| 16 | DOWNRIGHTFIRE | 17 | DOWNLEFTFIRE |

오른쪽 정책의 행동은 원본 엔진 호출 직전에 `3↔4`, `6↔7`, `8↔9`,
`11↔12`, `14↔15`, `16↔17`로 바꾼다. 나머지 행동과 원작 AI 제어 sentinel -1은 유지한다.
학습자와 frozen 상대 모두 변환하며, DuckLL 경기 평가에서도 같은 변환을 사용한다.
JavaScript joint-step API와 parity 검사에 전달하는 행동은 계속 실제 물리 방향이다.

`FIRE`는 키를 **누르고 있는 상태**다. 직전 프레임에 안 눌렸을 때만
`powerHit=1`을 원본 엔진에 전달한다. 계속 누르는 것과 누름/뗌 반복을 구분한다.
자신과 상대의 행동은 같은 사전 상태에서 결정하고 그 뒤 물리를 한 번 진행한다.

원본 프레임 순서를 그대로 사용한다.

1. 공과 월드 충돌/공 위치를 갱신한다.
2. 왼쪽, 오른쪽 순서로 착지 예상 지점을 계산하고 플레이어를 갱신한다.
3. 공과 플레이어의 충돌을 처리한다.
4. 바닥 접촉 결과로 승자를 정하고 관측을 만든다.

공 중심의 충돌 효과 x가 216 미만이면 오른쪽이 득점한다.
한 `step`은 양쪽이 동시에 행동한 **게임 물리 1프레임**이다. 원본 웹 게임의
`pikavolley.js`는 `normalFPS=25`이며, headless 학습은 실시간 대기 없이 진행한다.
메뉴, Ready 대기, 득점 후 화면 연출은 학습에 넣지 않는다.
원본 물리/RNG 파일 자체를 고치지 않으며 custom RNG hook에 환경별 xorshift32를
연결한다. 기본 Math.random과 난수열이 같다는 뜻은 아니다.

## 보상과 reset

### 최신 정책 양쪽 self-play 옵션

`configs/games/pikachu_volleyball_selfplay_env.json`의 `opponent=current_selfplay`는
하나의 현재 정책으로 양쪽 행동을 샘플링하고 양쪽 경험을 모두 PPO에 넣는다.
기존 `league` 모드는 별도 옵션으로 유지한다.

이 모드에서 trainer의 `num_envs`는 **게임 수가 아니라 학습자 스트림 수**다.
짝수여야 하며, 행 순서는 `[게임0 왼쪽, 게임0 오른쪽, 게임1 왼쪽, ...]`이다.
예를 들어 `num_envs=256`, `num_steps=128`은 128게임에서
`128게임 × 2명 × 128프레임 = 32,768`개 학습자 전이를 수집한다.
GAE는 `(시간, 학습자 스트림)`의 각 열에 독립적으로 계산하고,
그 뒤 평탄화해 하나의 PPO를 업데이트한다. 턴 교대용 부호 반전은 사용하지 않는다.

득점한 쪽은 +1, 실점한 쪽은 -1이며 양쪽 스트림을 함께 종료한다.
한 랠리가 1,800프레임을 넘기면 양쪽에 **(-1, -1)**을 주고 terminal로 종료한다.
따라서 시간초과에는 bootstrap하지 않으며, 다음 랠리의 가치/GAE가 섞이지 않는다.
시간초과 보상의 합은 -2이므로 이 설정 전체를 순수 제로섬 보상이라고 부르지 않는다.
진행 중 보상은 양쪽 모두 0이다. 쌍별 평균 학습 보상은 정상 득실점에서 상쇄되므로
실력 비교에는 외부 DuckLL 평가를 사용한다.

```powershell
python -m flashgame_rl train --game pikachu-volleyball --algorithm ppo --env-config configs/games/pikachu_volleyball_selfplay_env.json --num-envs 256 --num-steps 128 --num-minibatches 256 --update-epochs 2 --hidden-size 512 --learning-rate 0.0001 --gamma 0.99 --eval-interval 100 --seed 1 --device cpu --total-timesteps 29982720
```

위 설정은 미니배치 128개 샘플, rollout당 optimizer step 512회이며,
전체 915 rollout / 29,982,720 학습자 전이를 수행한다. 게임 물리 전이 수는 그 절반이다.
DuckLL 평가는 기존처럼 별도 모델 추론으로 수행하며 학습 버퍼에 넣지 않는다.

`eval_batch_profiles=true`를 환경 설정에 추가하면 13개 DuckLL 설정의 경기를
한 Node 런타임과 하나의 추론 배치로 평가한다. 각 게임의 규칙봇 설정과 물리/AI
난수 상태는 분리하며, 완료한 경기는 동결한다. 기본값 false는 기존 직렬 평가다.
이 옵션은 실행 중인 실험의 고정된 소스에는 영향을 주지 않는다.

한 에피소드는 한 랠리다. 득점 +1, 실점 -1, 중간 프레임 0이다.
1800프레임(원본 25 FPS 기준 72초) 동안 끝나지 않으면 학습자에게 -1의 absorbing terminal을 준다.
1800은 원본 게임의 규칙이 아니라 무한 랠리를 제한하기 위해 학습 환경에서 정한 값이다.
이는 승패가 없는 순수 시간 절단을 bootstrap하는 방식과 다르다.
시간초과는 task_timeout으로 따로 집계한다. 보상 shaping은 넣지 않는다.

학습자 코트는 매 랠리 교대한다. 서브는 두 랠리마다 교대해 각 환경이
네 가지 side/serve 조합을 차례로 경험한다. **기본값은 `initial_jitter=false`이며
학습과 평가 모두 원작 시작 위치·속도를 사용한다.** 실제 좌표에서 왼쪽 선수 x=36,
오른쪽 x=396, 양쪽 y=244, 공은 서브에 따라 x=56/376, y=0, vx=0, vy=1이다.
현재 기본선은 점수별 원작 위치를 사용하되, 15점 경기의 득점자 서브 연결과는 구분한다.

별도 비교 실험에서만 `initial_jitter=true`를 명시할 수 있다. 이때 왼쪽 선수 x에 0~24,
오른쪽 선수 x에 -24~0, 공 x에 -8~8을 더한다. 이 범위는 검증된 개선이나 원작 규칙이
아닌 선택적 휴리스틱이며 기본선에는 포함하지 않는다. 평가는 항상 위치 변동을 끈다.

종료 프레임의 `final_obs`, 보상, 길이, 성공 여부는 autoreset 이전 snapshot이다.
반환 `obs`만 새 랠리의 상태다. scalar는 종료 후 reset을 요구한다.
`active_mask`는 지원하지 않고 명시적으로 거부한다.

## Self-play, 상대 풀, search

각 월드에서 한쪽만 학습자의 rollout에 저장한다. 상대는 gradient가 없는
CPU 정책 복사본이다. 매 20 PPO update마다 새 복사본을 만들고 최대 8개를 보관한다.
랠리 시작 시 상대를 뽑고 그 랠리가 끝날 때까지 같은 복사본을 유지한다.

- 20%: 원작 규칙 AI
- 20%: 최근 frozen snapshot
- 60%: 이전 snapshot에서 균등 선택(이전 것이 없으면 초기 snapshot)

이것은 단순한 historical opponent pool이며 PFSP/Elo 기반 리그가 아니다.
DuckLL은 아래의 고정 평가 상대다. 학습 상대 풀에는 넣지 않는다.
현재 정책과만 대전할 때의 순환/망각을 줄이려는 기준 구성이다.
강한 정책이나 Nash equilibrium으로의 수렴을 보장하지 않는다.
Gym 환경만 사용할 때 learner를 붙이지 않으면 원작 AI가 상대다.
학습 runner는 첫 reset 전과 각 PPO update 후 `update_training_policy`를 호출한다.

Search는 이 기준선에 필요 조건이 아니다. 피카츄배구는 실시간 동시 행동 게임이므로
턴제 AlphaZero의 MCTS를 그대로 옮기기 어렵고 상대 행동의 불확실성을 다뤄야 한다.
단순 공동 행동 분기는 프레임마다 최대 18×18=324개다. 나중에 필요하다면 짧은
model rollout, 상대 정책을 이용한 탐색, macro-action 등을 독립적으로 비교한다.

참고: [실시간 게임의 self-play 연구](https://arxiv.org/abs/1904.03821),
[AlphaZero](https://arxiv.org/abs/1712.01815).
위 기준 구성은 해당 논문의 재현을 주장하지 않는다.

## 평가와 저장 범위

기본 평가 대상은 `eval_opponent=duckll13`이다. DuckLL 8.0의 고정 commit
`21e32c13becec2a55fe24082d8720667b894cd76`을 사용한다.
UI의 L0~L10 프리셋 11개에 **L10+serve, L8+serve**를 추가한다.
추가 두 개는 해당 기본 프리셋의 `serve`만 켜며, 양쪽 서브 기술은 전부 허용한다.
옵션 전체와 영상의 사다리 순서는
`games/pikachu_volleyball/assets/duckll_levels.json`에 고정한다.
이는 AI 엔진 버전 13종을 뜻하지 않으며 레벨 번호도 강도 순서로 취급하지 않는다.
[영상 4:28](https://www.youtube.com/watch?v=-_GaKN6wric&t=268s)에서 추가 두 설정을 확인했다.

기본 중간 평가는 `eval_episodes=2`로 **설정마다 좌우 한 경기, 총 26경기**다.
`eval_winning_score=15`는 15점 선승이다. 보호된 실험 launcher는 학습 후 best/final에
대해 각각 `eval_episodes=20`으로 **13×20=260경기**를 별도 감사하고 기존 checkpoint를
덮어쓰지 않는다. 이 감사에서는 단계마다 왼쪽/오른쪽 10경기씩,
각 코트에서 왼쪽/오른쪽 첫 서브 5경기씩 배정한다. 첫 서브 이후는 원작처럼
득점자가 서브한다. 학습의 교대 서브와 구분한다.
평가에서는 위치 jitter를 끄고 greedy 정책을 사용한다.
고정 seed를 물리 난수와 DuckLL의 별도 AI/서브 난수 스트림에 각각 연결한다.
원본 DuckLL physics/RNG 파일은 수정하지 않고 UI를 DOM 없는 shim으로 대체한다.

경기는 양쪽 중 누군가 15점을 얻을 때 끝난다. `eval_max_steps=1800`은
**한 랠리**의 최대 프레임이다. 넘으면 해당 경기는 미완료 timeout으로 기록하고,
가상의 득점/승리를 만들지 않는다. 전체 경기 승률은 wins/요청 경기 수이므로
미완료 경기는 승률 분모에 남는다. 시간초과와 실제 패배는 별도 집계한다.

전체/단계별/좌우별 경기 승패, 득실점, 득점 비율, 미완료 수를 저장한다.
`all_levels_swept`는 13개 모두 요청한 경기를 전승한 경우에만 true다.
이 결과는 **DuckLL 상대 경기 승률**이며 사이트의 학습된 AI 상대 승률이 아니다.
영상과 같은 13가지 설정을 사용하되 미공개 seed나 평가 세부 조건까지 동일하다고
주장하지 않는다. 기존 원작 AI의 랠리 평가는 `eval_opponent=builtin`으로만 선택한다.

generic runner는 전체 모델/설정 출력, TensorBoard, 매 100 update 평가,
best/latest/final checkpoint, 10초 간격 콘솔 진행 상황을 제공한다.
best는 **13개 설정의 경기 승률을 동일 가중 평균한 값**
(`duckll13_macro_match_win_rate`)이 높은 모델이며 동률이면 기존 것을 유지한다.
TensorBoard에도 각 설정의 승률을 기록한다.
중단 시 interrupted 모델은 보관하지만 이 runner의 **학습 재개는 아직 지원하지 않는다**.
상대 풀/환경 난수열까지 복원하는 resume 기능은 별도 작업이다.
사이트 모델 형식(35차원·tanh)과 이 모델(36차원·ReLU)은 다르므로,
사이트와 대결할 때는 별도 inference bridge가 필요하다.

과거 원작 AI 128랠리 기준으로 측정한 학습 소요 시간과 중간 26경기·최종 260경기
평가 비용은 구분한다. 빠른 중간 평가는 전체 seed에 대한 성공확률 추정이 아니다.

검증:

```powershell
python -m unittest tests.test_duckll_evaluation tests.test_pikachu_volleyball tests.test_extensions -v
```

직접 원본 엔진 호출과 wrapper의 행동열 대조는 finite validation이다.
원작 실행 파일과 모든 상황에서 동일함을 증명한 것은 아니다.
# DuckLL 직접 대전 학습 옵션

`duckll_sampling="curriculum_side_rehearsal"`은 좌우 단계가 독립적인 선택 옵션이다.
각 코트의 현재 설정에 대한 최근 최대 100랠리 중 최소 50개, 승률 70%를
만족하면 그 코트만 다음 설정으로 이동한다. 상대를 고르는 시점의 실제 코트를
사용하며, 경기 중에는 상대·코트·선수·봇·RNG를 그대로 유지한다.
상대 선택 비율은 코트별 현재 65%, 코트별 과거 복습 25%, 전체 13설정 10%다.
과거 복습 가중치는 선택된 코트의 최근 승률 `w`에 대해 `0.05+(1-w)^2`이며,
기록이 없으면 `w=0`으로 둔다. 과거가 없으면 현재 비율은 90%다.
평가 결과는 사용하지 않고, 시간초과는 해당 코트의 랠리 패배로 센다.
`curriculum_frontier_by_side`에 좌우 단계를 따로 기록하고 기존
`curriculum_frontier`에는 둘 중 낮은 단계를 기록한다. 기존 커리큘럼 옵션의
양쪽 공동 진입 조건과 난수 추출 순서는 유지한다. 성능 향상은 검증 전 가설이다.

`duckll_sampling="curriculum"`은 L0부터 시작하는 선택 옵션이다. 현재 상대에
대한 최근 최대 100랠리 중 코트별 최소 50랠리와 승률 70%를 모두 만족하면
다음 설정으로 이동한다. 이는 학습 상대 배정 기준이며 phase 1 통과 판정이
아니다. 상대 선택은 현재 설정 65%, 이미 지난 설정 25%, 전체 13설정 10%다.
첫 설정에서는 과거 설정이 없으므로 현재 설정 90%, 전체 설정 10%다.
시간초과는 패배로 집계한다. 평가 결과는 커리큘럼에 입력하지 않으며
평가는 계속 13설정 전체에 대해 수행한다. 기본 `uniform`은 유지한다.

`opponent="duckll13"`은 랠리마다 DuckLL 13설정 중 하나를 균등 추출한다.
한 물리 게임당 학습자는 한 명이며, 좌우와 최초 서브를 교대한다. 양쪽
코트의 학습자 데이터가 같은 PPO 모델을 업데이트한다. `current_selfplay`의
동시 두 학습자 수집과 구분해야 한다. `num_envs=256`이면 이 옵션에서는
물리 게임도 256개이며, 128 steps의 배치는 32768개다.

상대는 평가와 같은 고정 DuckLL 엔진/설정이며, 평가용 시드나 평가 궤적은
학습 버퍼로 전달하지 않는다. 목표 봇을 학습 상대에 포함하므로 결과는
해당 봇들에 대한 성능이며, 보지 못한 봇에 대한 일반화로 해석하지 않는다.
`duckll_rallies.mjs`는 `MatchBatch`를 1점 선승으로 사용하고 끝난 게임만
초기화한다. 실제 15점 경기의 승자 서브 연속성은 최종 평가에서 확인한다.

기존 36차원 정규화 관측, 우측 관측/행동 반전, 프레임별 결정 및 희소 보상은
유지한다. 득점 +1, 실점 -1, 진행 중 0, 1800프레임 시간초과 -1이며,
학습 상대 봇의 경험은 PPO에 넣지 않는다. 원작 시작 상태만 지원한다.
