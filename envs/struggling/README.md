# 고군분투 (Struggling) — `struggling`

https://github.com/user-attachments/assets/f19261eb-b8ed-424c-98cc-c8e9d4cdad2c

<sub>한 에피소드 전체 (3분 57초, 엔딩까지), 원본 게임과 원본 소리. GitHub 첨부 크기(10 MB)에 맞춰 다시 압축했다.</sub>

최고 모델 [`checkpoints/struggling/best.pt`](../../checkpoints/struggling/best.pt) (PQN, 27,852,800 step).
평가 패턴 16개 중 15개에서 엔딩에 도달했다(클리어율 0.9375). 영상은 평가 에피소드 하나(6,949프레임, 1,063블록)의
입력과 지형 추첨을 원본 SWF에서 그대로 재생한 것이다. 원본 엔진 로그와 simulator가 6,949프레임 전부에서 일치했다.
점수도 매 프레임 일치했다(최종 58,835점). 동전 배치는 원본 게임이 추첨한 것이다.
소리는 Ruffle web 믹서의 출력을 이상적인 시계로 받은 것이다.

## 게임

Flash 게임 *고군분투*의 일반 모드. 고양이가 오른쪽으로 자동으로 달리고, 플레이어는 마우스 버튼 하나만 쓴다.

- 달리는 중에 누르면 **점프**한다.
- 공중에서 다시 누르면 **로프**를 비스듬히 쏜다. 로프가 건물에 걸리면 매달려 그네를 탄다.
  누르고 있으면 올라가고 떼면 내려간다. 높이 올라가거나 많이 돌면 회전 점프로 떨어져 나온다.
- 바닥 사이의 구멍에 떨어지거나 매달린 채 너무 내려가면 죽는다.
- 블록을 일정 수 지나면 레벨이 오르고 속도가 빨라진다. 레벨 6 끝의 엔딩 블록에 도착하면 클리어다.
- 동전은 점수만 올린다.

학습은 SWF의 규칙과 지도 패턴을 Python으로 옮긴 simulator로 한다. 실행할 때 게임 파일이 필요 없다.

| 위치 | 역할 |
|---|---|
| [`games/struggling/simulator/engine.py`](../../games/struggling/simulator/engine.py) | 입력 → 지형 → 캐릭터 → 로프 순서의 한 프레임 |
| [`games/struggling/simulator/score.py`](../../games/struggling/simulator/score.py) | 동전 점수 (보고용) |
| [`games/struggling/assets/struggling.json`](../../games/struggling/assets/struggling.json) | SWF에서 추출한 지도 패턴과 상수 |
| [`env.py`](env.py) · [`state.py`](state.py) · [`reward.py`](reward.py) | 환경 · 관측 · 보상 |

## 목표

- **게임 목표:** 죽지 않고 레벨 6의 엔딩까지 간다(동전 점수는 부가).
- **점수 보호:** 원본은 `getTimer()`와 `Date`의 차이가 변하면 스피드핵으로 보고 점수 추가를 버린다. 가상 시계로 원본을 실행할 때는
  두 시계가 함께 흘러야 점수가 정상으로 오른다(`record_ruffle_web.py`의 `pin_date=False`).
- **학습 목표:** 생존 프레임을 최대화하고 엔딩 블록이 생성되면 성공으로 끝난다. 동전 점수는 보상에 넣지 않는다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | 고양이 `y, dy`, mode(run/jump/shoot/rope/spin), 캐릭터·로프 콜백, pose, 버튼/click, 로프 끝 `tx, ty`, 회전, speed·level·count·nextway, 화면의 블록 6개(종류·x), **아직 생성하지 않은 지도 큐 27칸**, 지도 추첨 RNG |
| 시작 | 원본 초기화(결정적). y=365, 바닥 블록 6개, 빈 큐 |
| 행동 | `Discrete(2)`: 0 버튼 뗌, 1 버튼 누름. 클릭 횟수가 아니라 **누름 상태**다 |
| 전이 | 입력 edge → 지형/동전 이동·생성 → 캐릭터 → 로프. 큐가 비면 레벨별 확률로 다음 지도 패턴을 추첨한다 |
| 관측 | float32 167차원: 연속값 11 + mode/character/rope/pose one-hot + 블록 6×5 + 큐 27×4 + 큐 길이 |
| 보상 | 살아 있는 프레임 +0.01, 죽은 프레임 −1. 클리어 보너스 없음 |
| 종료 | 사망 또는 엔딩 블록(종류 4) 생성 프레임에 `terminated` (후자는 `success`) |
| 잘림 | 기본 없음. `max_episode_steps`를 주면 `truncated` |
| 1 step | 30 fps 게임의 1프레임 |

행동은 이전 프레임의 버튼과 비교한 edge로 처리한다.

| 이전 버튼 | 행동 | 효과 |
|---:|---:|---|
| 0 | 1 | 새 누름: run이면 점프, jump이면 로프 발사 |
| 1 | 1 | 계속 누름: 새 점프·발사 없음 (로프에 매달린 동안에는 상승) |
| 1 | 0 | 뗌 |

다시 점프하려면 0으로 뗀 다음 1을 보내야 한다.

**왜 큐가 관측에 있나:** 화면의 블록 6개가 같아도 이미 추첨된 큐가 다르면 다음 지형이 다르다.
큐까지 넣어야 생존 문제의 Markov 상태가 된다. 동전 점수를 재현하는 데 필요한 동전 상태는 관측에 없다.

물리 식(점프 중력, 로프 각도, 착지 판정)과 관측 인덱스 전체는 [MDP 상세](../../docs/mdp/struggling.md)에 있다.

## 수정하기

- **State:** [`state.py`](state.py)의 `SCALARS`가 숫자 항목의 포함·순서를, `GROUPS`가 관측 블록을 정한다. 수식은 `encode()`에 있다.

  ```python
  SCALARS = ('(y-365)/365', 'dy/45')
  GROUPS = ('scalars', 'mode', 'blocks', 'queue')
  ```

  관측에서 항목을 빼도 simulator 내부 상태는 그대로다. `BLOCK_SLOTS`/`QUEUE_SLOTS`는 물리 배열 규격이므로 관측을 줄이는 옵션이 아니다.
- **Reward:** [`reward.py`](reward.py)의 `frame_reward`. `dead`, `success`, config, 전이 후 simulator 상태(`y, dy, mode, rope, level, coin_score` 등)와 행동을 받는다.

## 실행

```powershell
flashgame-rl train --game struggling --algorithm pqn --total-timesteps 24000000 --seed 1
flashgame-rl evaluate checkpoints/struggling/best.pt --output evaluation.json
# 원본 게임 재생 녹화: 평가 에피소드 복원 → 재생 SWF 생성 → Ruffle web에서 녹화·대조
python -m tools.benchmark.replay_struggling --checkpoint checkpoints/struggling/best.pt --output <dir>
python -m tools.benchmark.record_ruffle_web struggling --output <dir>
```

## 더 보기

- [MDP 상세: 물리 식, 관측 인덱스, 실측 trace](../../docs/mdp/struggling.md)
- [환경 전체 구조](../README.md)
