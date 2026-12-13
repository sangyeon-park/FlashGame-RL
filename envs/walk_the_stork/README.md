# 황새 걷기 (Walk the Stork) — `walk-the-stork`

![best model](../../docs/media/walk-the-stork.webp)

최고 모델 [`checkpoints/walk-the-stork/best.pt`](../../checkpoints/walk-the-stork/best.pt) (PPO, 24,985,600 step).
원래 시작 상태에서 한 번의 결정적 에피소드로 **78,010 m**를 걷고 넘어졌다. 영상은 원본 SWF를 Ruffle에서 실행하고
모델이 게임의 실제 상태를 받아 키를 고른 장면이다(위는 그중 8초).

## 게임

Flash 게임 *Walk the Stork*. 화면의 황새는 자동으로 걸어 나가고, 플레이어는 ←/→ 키로 몸의 기울기만 조절한다.
몸이 앞이나 뒤로 너무 기울면 넘어지고 게임이 끝난다. 걸은 거리가 점수다.
걸을수록 입력의 세기와 기울어지는 가속이 함께 커져서 점점 어려워진다.

이 저장소는 원본 SWF의 프레임 계산을 Python으로 옮긴 simulator로 학습한다.
실행할 때 게임 파일이 필요 없다. SWF는 재배포하지 않고 [`provenance.json`](../../games/walk_the_stork/assets/provenance.json)에 해시만 기록한다.

| 위치 | 역할 |
|---|---|
| [`games/walk_the_stork/simulator/physics.py`](../../games/walk_the_stork/simulator/physics.py) | 원본 SWF의 한 프레임 산술 (`transition`) |
| [`env.py`](env.py) | episode, reset, 종료, 통계, vector/tensor 환경 |
| [`state.py`](state.py) | 모델 입력 항목·순서·정규화 |
| [`reward.py`](reward.py) | 보상 계산 |

## 목표

- **게임 목표:** 넘어지지 않고 최대한 멀리 걷는다. 끝이나 클리어가 없다.
- **학습 목표:** 넘어지기 전까지 살아 있는 프레임 수를 최대화한다. 거리 점수는 보고용이고 보상에 더하지 않는다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | `s=(b, v, q)`: 몸 회전각(도), 한 프레임의 각속도(도/프레임), 원본 `bi`(입력 세기·기울기 가속 계수) |
| 시작 | `b=0, v=1, q=1`. 결정적이며 난수가 없다 |
| 행동 | `Discrete(3)`: 0 ←, 1 입력 없음, 2 → |
| 전이 | 원본 SWF 산술, 기본 float64 (아래) |
| 관측 | float32 3차원 `[(b+180)/360, v/100, q/100]` |
| 보상 | 살아 있는 프레임 +0.01, 넘어진 프레임 −1 |
| 종료 | 프레임 **시작** 각도가 `b<-110` 또는 `b>80`이면 `terminated` |
| 잘림 | 기본 없음. `max_episode_steps`를 주면 `truncated` |
| 1 step | 30 fps 게임의 1프레임 |

한 프레임의 계산(`u=a-1`):

```text
q' = q + 0.002
dead = (b < -110) or (b > 80)        # 이전 각도로 판정
v' = v + u*q' + (b/3) * q'/100       # 입력 + 기울기 가속
b' = wrap(b + v')                    # [-180, 180]
if dead: b' = b, v' = 0
```

- 사망은 **이전** 각도로 판정하므로, 각도가 범위를 넘은 프레임에는 아직 살아 있고 그다음 프레임에 −1을 받는다.
- 기울기 항 `b·q'/300` 때문에 기울수록 더 빨리 넘어진다. 같은 입력의 효과도 `q`가 커질수록 세진다.
- 세 값 `(b, v, q)`만으로 다음 상태와 생존이 정해진다. 따라서 관측은 생존 문제의 완전한 상태다
  (보고용 누적 거리는 별도 통계다).

## 수정하기

- **State:** [`state.py`](state.py)의 `FEATURES`가 입력 항목과 순서를 정한다. 계산식은 `encode()`의 `values`에 있다.
  `INITIAL_STATE`는 물리 reset 값 `(b, v, q)`다.

  ```python
  # q를 모델 입력에서 빼는 예: 물리의 q는 그대로 계산된다.
  FEATURES = ('(b+180)/360', 'v/divisor')
  ```

- **Reward:** [`reward.py`](reward.py)의 `frame_reward`를 고친다. 이 함수는 `terminated`, config, 다음 물리 상태 `(b,v,q)`, 행동을 받는다.
  크기만 바꿀 때는 환경 JSON의 `alive_reward`/`death_reward`를 바꿔도 된다.
- 물리 변수의 의미나 전이식을 바꾸려면 `physics.py`를 같은 계약으로 수정한다.

관측 공간과 PPO/PQN 입력 차원은 `state.py`를 따라 자동으로 바뀐다. 기존 checkpoint는 이전 입력을 전제로 하므로 새 run으로 학습한다.

## 실행

```powershell
flashgame-rl train --game walk-the-stork --algorithm ppo --total-timesteps 24000000 --seed 1
flashgame-rl evaluate checkpoints/walk-the-stork/best.pt --output evaluation.json
# 원본 게임 녹화 (로컬 SWF, Ruffle web, FFDec 필요)
python -m tools.benchmark.record_ruffle_web stork --checkpoint checkpoints/walk-the-stork/best.pt --frames 2700 --output <dir>
```

## 더 보기

- [MDP 상세: 실측 trace, 관측 인덱스, 경계 예시](../../docs/mdp/walk-the-stork.md)
- [환경 전체 구조](../README.md)
