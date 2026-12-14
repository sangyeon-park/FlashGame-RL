# 피카츄 배구 (Pikachu Volleyball) — `pikachu-volleyball`

https://github.com/user-attachments/assets/4843e6ee-08cf-450c-99a6-8c675608004f

https://github.com/user-attachments/assets/bdc9694c-ccd8-4196-ab07-1e5aa10e0871

<sub>한 경기 전체 (11분 12초, 15:8). GitHub 첨부 크기(10 MB) 때문에 두 부분(각 5분 36초)으로 나누고 432 px로 줄여 압축했다.</sub>

최고 모델 [`checkpoints/pikachu-volleyball/best_left.pt`](../../checkpoints/pikachu-volleyball/best_left.pt),
[`best_right.pt`](../../checkpoints/pikachu-volleyball/best_right.pt) (PPO, CUDA self-play iteration 1280, 5,368,709,120 step).
코트마다 네트워크가 하나씩이다. 웹사이트의 공개 모델(왼쪽 v5 / 오른쪽 v6)을 상대로 로컬에서 20전 20승을 거뒀고,
공식 사이트 대전에서도 10전 10승을 거뒀다.
영상(왼쪽이 이 모델, 오른쪽이 사이트 v6)은 로컬에 고정한 사이트 사본에서 사이트의 렌더러로 그린 15:8 경기다.
소리는 **재구성**이다. 같은 경기를 다시 돌리며 사이트의 소리 객체가 매 프레임 부른 재생·정지 호출을 기록하고,
사이트의 원본 음원 파일을 사이트와 같은 음량·좌우 위치(스테레오 ±0.75)·압축기 구성으로 오프라인 렌더링했다.
사이트 기본 설정대로 배경음악은 꺼져 있고 효과음만 나온다. 다시 돌린 경기의 점수·물리 프레임 수·영상 프레임 수가 녹화와 같았다.

## 게임

1997년 일본 게임 *対戦ぴかちゅ～ ビーチバレー編* (SACHI SOFT / Satoshi Takenouchi)을
[gorisanson](https://github.com/gorisanson/pikachu-volleyball)이 JavaScript로 옮긴 버전이다.

- 네트 양쪽의 피카츄가 공을 상대 코트 바닥에 떨어뜨리면 1점을 얻는다. 먼저 15점을 낸 쪽이 이긴다.
- 방향키로 움직이고 점프한다. 강타 키를 누르면 공중에서는 스파이크, 땅에서는 다이빙을 한다.
- 득점한 쪽이 다음 서브를 한다. 원본 게임은 25 fps다.

학습은 고정한 원본 JavaScript 물리를 Node에서 실행하거나, 같은 물리를 옮긴 CUDA backend에서 실행한다.
원본 파일은 `flashgame-rl fetch-pikachu`가 받아 SHA-256을 확인하며 저장소에 넣지 않는다.

| 위치 | 역할 |
|---|---|
| [`games/pikachu_volleyball/simulator.mjs`](../../games/pikachu_volleyball/simulator.mjs) | 고정 원본 JS 물리의 Node batch 실행 |
| [`games/pikachu_volleyball/physics.cu`](../../games/pikachu_volleyball/physics.cu) | 선택 CUDA 물리 backend |
| [`env.py`](env.py) · [`state.py`](state.py) · [`reward.py`](reward.py) · [`config.py`](config.py) | 환경 · 관측 · 보상 · 설정 |
| [`opponents.py`](opponents.py) · [`selfplay.py`](selfplay.py) | 고정 상대 풀, self-play |
| [`evaluate.py`](evaluate.py) · [`duckll.py`](duckll.py) | 좌우/서브별 평가, DuckLL 고정 평가 상대 |
| [`cuda.py`](cuda.py) · [`evaluate_cuda.py`](evaluate_cuda.py) · [`mastery.py`](mastery.py) | CUDA 학습·평가 경로 |

## 목표

- **게임 목표:** 15점 경기에서 이긴다.
- **학습 목표:** 랠리마다 득점한다. PPO의 에피소드 경계는 **랠리 하나**다.
  평가는 원본 15점 경기 규칙으로 하고, 원작 AI·DuckLL 프리셋(L0–L10, 서브 변형)·사이트 모델을 상대로 좌우 코트를 따로 잰다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | 두 선수의 위치·속도·상태·애니메이션·다이빙 방향, 공의 위치·과거 위치·속도·강타 여부, 직전 강타 키, 물리/AI 난수 |
| 시작 | 원본 초기 위치와 서브 규칙. 기본 `initial_jitter=false` |
| 행동 | `Discrete(18)`: {없음, 위, 오른쪽, 왼쪽, 아래, 대각선 4} × {강타 없음, 강타}. **자기 코트를 왼쪽으로 본 좌표계**다 |
| 전이 | 양쪽이 같은 사전 상태에서 행동을 고른 뒤 원본 한 프레임: 공 이동·벽 충돌 → 왼쪽, 오른쪽 선수 갱신 → 공-선수 충돌 → 바닥 판정 |
| 관측 | float32 36차원: 자기 13 + 상대 13 + 공 9 + 실제 코트(−1 왼쪽 / +1 오른쪽) |
| 보상 | 득점 +1, 실점 −1, 랠리 시간초과 −1, 그 밖 0 |
| 종료 | 득점·실점·시간초과는 `terminated` (다음 랠리로 bootstrap하지 않음) |
| 시간초과 | 랠리가 1,800프레임을 넘으면 실패(−1)로 끝난다. `truncated`가 아니다 |
| 1 step | 양쪽이 동시에 행동한 물리 1프레임 |

**코트 반전:** 오른쪽 선수의 관측은 x 좌표를 `432-x`로, 다이빙 방향과 공 x 속도의 부호를 뒤집는다.
그래서 양쪽 모두 자기가 왼쪽 코트에 있는 관측을 받는다. 행동도 엔진에 넘기기 직전에 좌우를 바꾼다(3↔4, 6↔7 …).
원본 물리는 좌우가 완전히 대칭이 아니므로(벽 반사 `x<20 || x>432`) 마지막 관측에 실제 코트를 넣는다.

**강타:** `FIRE`는 키를 누르고 있는 상태다. 직전 프레임에 누르지 않았을 때만 원본 엔진에 강타를 전달한다.

**상대:** self-play는 현재 정책과 과거 snapshot(최대 8개, 20 update마다) 그리고 원작 규칙 AI를 섞어 상대로 쓴다.
최고 모델은 CUDA self-play로 학습했다. DuckLL은 평가 전용 상대로 학습 풀에 넣지 않는다.

관측 36개의 인덱스와 고정 정규화 범위, 평가 프로토콜, 기타 학습 옵션은 [MDP 상세](../../docs/mdp/pikachu_volleyball.md)에 있다.

## 수정하기

- **State:** [`state.py`](state.py). 좌우 반전과 정규화가 같은 파일에 있다. 관측을 바꾸면 `policy_frame` 규약도 함께 바뀐다.
- **Reward:** [`reward.py`](reward.py). 자기 코트 체류 벌점(`own_court_penalty`)과 프레임 벌점(`frame_penalty`)은 설정 옵션이다.

## 실행

```powershell
flashgame-rl fetch-pikachu
python -m games.pikachu_volleyball.prepare
flashgame-rl train --game pikachu-volleyball --algorithm ppo --total-timesteps 24000000 --seed 1
```

CUDA backend 설정과 성능은 [GPU 시뮬레이션](../../docs/GPU_SIMULATION.md)에 있다.

## 더 보기

- [MDP 상세: 관측 인덱스, 행동 반전, 평가](../../docs/mdp/pikachu_volleyball.md)
- [코트별 self-play / DuckLL / 사이트 모델 비교](../../docs/comparisons/pikachu_threeway_courts_20261026.md)
- [환경 전체 구조](../README.md)
