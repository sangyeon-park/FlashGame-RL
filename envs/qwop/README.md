# QWOP — `qwop` (version `html`, `flash`)

| `html` (기본) | `flash` |
|---|---|
| [`checkpoints/qwop/html/best.pt`](../../checkpoints/qwop/html/best.pt) PPO, 29,900,800 step | [`checkpoints/qwop/flash/best.pt`](../../checkpoints/qwop/flash/best.pt) PPO, 25,804,800 step |
| 100 m를 넘어지지 않고 완주, 게임 시간 **41.20초** (seed 10001). 원본 HTML5 게임에서 녹화 | 100 m 완주, 게임 시간 **51.13초** (seed 10001). 원본 Flash 물리 |

**`html`** — 한 에피소드 전체 (47초). 원본 웹 페이지가 재생한 화면과 WebAudio 소리를 그대로 녹화했다.

https://github.com/user-attachments/assets/ec7c4d4f-0302-446d-80b0-2417b9e11b53

**`flash`** — 한 에피소드 전체 (54초). 원본 SWF를 Ruffle에서 재생한 화면이다. 소리는 **재구성**이다: 원본 ActionScript의 소리 규칙(머리 속도에 따른 관중 소리 음량, 넘어질 때 충격 속도에 따른 효과음)을 같은 에피소드의 기록에 적용하고, SWF에 든 원본 음원으로 합성했다. 이 판에서는 넘어지지 않아 관중 소리만 난다.

https://github.com/user-attachments/assets/74876296-a463-4678-9715-37732ed1c516

<sub>두 영상 모두 GitHub 첨부 크기(10 MB)에 맞춰 다시 압축했다.</sub>

## 게임

Bennett Foddy의 *QWOP*. 육상 선수의 양 허벅지(Q/W)와 종아리(O/P)를 키 네 개로 따로 움직여 100 m 트랙을 달린다.
키를 누르면 관절 모터가 정해진 방향으로 돌고, 나머지는 Box2D 물리가 정한다.
머리나 팔이 트랙에 닿으면 넘어진 것으로 끝난다. 50 m 지점의 허들은 넘어도 되고 부딪혀도 된다.
100 m 끝의 모래판에 발로 착지하면 완주다.

한 게임 ID에 두 version이 있다. 선택은 `--version` 또는 `version=`이다.

| version | 실행 | 내부 ID |
|---|---|---|
| `html` (기본) | 원본 HTML5 JavaScript와 Box2D. 기본 backend는 Chrome, 그 밖에 Node 프로세스와 embedded(MiniRacer) | `qwop` |
| `flash` | 원본 SWF의 ActionScript Box2D. `ruffle`(Ruffle 0.6.0에서 원본 SWF 실행) 또는 `direct`(추출한 물리·게임 제어를 Node에서 실행) | `qwop/flash` (예전 ID `qwop-flash`도 읽힘) |

원본 파일은 저장소에 없다. `flashgame-rl fetch-qwop`이 HTML5 원본을 받아 SHA-256을 확인한다.
Flash 원본은 `games/qwop/flash/build.py`가 받아 빌드한다.

| 위치 | 역할 |
|---|---|
| [`html/env.py`](html/env.py) · [`html/backends.py`](html/backends.py) · [`html/tasks.py`](html/tasks.py) | backend 선택, Chrome/process/embedded/Node 배치, task별 episode 관리 |
| [`html/native_state.js`](html/native_state.js) | 원본 엔진 상태 288필드 export (backend 공통 통신 규격) |
| [`html/reward.js`](html/reward.js) · [`html/reward.py`](html/reward.py) | 엔진 안에서 계산하는 native 보상 · Python task 보상 |
| [`html/state.py`](html/state.py) | 288필드 → 모델 입력 253차원 |
| [`games/qwop/html/runtimes/`](../../games/qwop/html/runtimes) | 원본 JS 실행 adapter와 Node engine |
| [`flash/`](flash) | Flash version의 config · env · state · evaluate |

## 목표

- **게임 목표:** 넘어지지 않고 100 m를 달려 모래판에 착지한다. 기록은 걸린 시간이다.
- **학습 목표:** 넘어지지 않은 채로 빠르게 앞으로 달린다. 완주는
  `gameEnded AND jumpLanded AND NOT fallen`일 때만 성공이다. 넘어지면서 착지 플래그가 켜진 경우나 몸통이 100 m를 지난 것만으로는 성공이 아니다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | Box2D world 전체(신체·허들·바닥의 위치/속도/각도, 관절, 접촉, solver cache), Q/W/O/P 상태, 게임 플래그(jumped, jumpLanded, fallen, gameEnded), 카메라, 프레임 수 |
| 시작 | 원본 초기 world. 난수 없음. seed는 무작위 정책의 행동 난수에만 쓴다 |
| 행동 | `Discrete(16)` 키 마스크 `a = Q + 2W + 4O + 8P`. 한 step 동안 유지. Q·W를 같이 누르면 Q, O·P는 O가 우선 |
| 전이 | 입력 설정 → `scoreTime += 1/30` → 머리 안정 토크 → 관절 모터/limit → `world.step(0.04, 5, 5)` → 카메라·점수 → 종료 판정 |
| 관측 | float32 253차원: 신체 14×6, 관절 12×11, 트랙·허들 접촉 14+14, 카메라, 게임 플래그 5, 점수·시간·프레임 |
| 보상 | 최고 모델(두 version): `humanoid+speed` (아래) |
| 종료 | 넘어짐 또는 착지(`terminated`). task 제한 7,500프레임도 task 종료로 `terminated` (bootstrap 0) |
| 1 step | 게임 표시 시간 1/30초, 물리 dt 0.04초 (둘은 다르다) |

키의 효과:

| 키 | 오른 hip | 왼 hip | 오른 knee | 왼 knee |
|---|---:|---:|---:|---:|
| Q | +2.5 | −2.5 | | |
| W | −2.5 | +2.5 | | |
| O | | | +2.5 | −2.5 |
| P | | | −2.5 | +2.5 |

단위는 rad/s이고, Q/W는 어깨·팔꿈치도 움직인다. O/P는 hip 각도 제한도 바꾸는데, **키를 떼도 제한이 원래대로 돌아가지 않는다.**
그래서 관측에 실제 관절 limit 값이 들어 있다.

### 보상

HumanoidBench Run을 QWOP에 맞춘 프레임 보상이다. 네 점수를 곱하므로 머리가 낮거나 몸이 뒤집히면 빨라도 보상이 작다.

```text
R_h = 10 ** -(max(H - h, 0) / (H/4))**2      # 머리 높이 h, H = 1.3 m
R_u = clip((u + 1)/1.9, 0, 1)                 # 몸통의 수직 정도 u = -sin(torso.angle)
R_c = 0.8 + 0.2 * mean(max(0, 1 - e_i**2))    # 어깨·엉덩이·무릎 6개 모터 토크 / 상한
R_m = clip(v / V, 0, 1) ** 2                  # humanoid+speed: 질량가중 COM 전진 속도, V = 3 m/s
reward = R_h * R_u * R_c * R_m
```

- 최고 모델 두 개는 `humanoid+speed`(V=3 m/s, 속도 항 제곱)로 학습했다.
- 기본 task `run`(=`humanoid`)은 속도 항이 `(1 + 5·clip(v/V,0,1))/6`, `V = 100/45.53 m/s`(인증된 100 m 기록의 평균 속도)다.
- 그 밖의 task: `completion_distance`, `completion_time`, `bounded_progress`, `landing_dense`, `completion_priority`, `progress`, `humanoid+time`.
  수식은 [QWOP MDP](../../docs/mdp/qwop.md)에 있다.
- `best.pt`는 평가 에피소드의 평균 return이 가장 큰 모델이다. 완주율, 거리, 100 m 시간은 따로 보고한다.

### 관측에 대해

원본 엔진은 288필드를 내보내고, 보상을 계산한 **다음** `state.py`가 253개를 고른다.
키 상태 4개(다음 행동이 덮어씀), 각 신체의 sin/cos 28개(angle에서 계산됨), 바닥 타일 x 3개를 뺐다.
solver cache를 많이 담지만 Box2D 상태 전체는 아니므로, 관측 기준으로는 숨은 상태가 있는 POMDP다.

### version 차이

| | `html` | `flash` |
|---|---|---|
| 물리 | HTML5 Box2D (float64) | ActionScript Box2D. `direct`는 Windows CRT 수학 함수로 같은 계산 |
| 입력 효과 | 같은 프레임 | 원작대로 한 프레임 늦게 물리에 반영 |
| 허들 | 처음부터 존재 | 접근할 때 생성 (그 전 허들 채널은 0) |
| 관측 | 253 | html과 같은 이름·순서·정규화의 253 |
| 실행 속도 | Chrome 6 worker | `direct`가 빠르고, `ruffle`은 검증 기준 |

## 수정하기

- **State:** [`html/state.py`](html/state.py)의 `FEATURES`(이름 기반 포함/순서), `SCALES`(추가 배율). 원본 필드 이름은 `NATIVE_FEATURES`에 있다.
  새 계산 값은 `derived_features`에 정의한다.

  ```python
  FEATURES = ('torso.x/1000', 'torso.vx/20', 'torso.angle/pi', 'QDown')
  SCALES = {'torso.vx/20': 2.0}

  def derived_features(native):
      return {'torso.speed': (native[:,5].square()+native[:,6].square()).sqrt()}
  ```

  보상은 모델 입력과 별개로 원본 엔진 상태를 읽으므로, 입력 순서를 바꿔도 보상은 바뀌지 않는다.
  288필드 규격(`native_state.js`) 변경은 통신 ABI 변경이라 runtime 수정이 함께 필요하다.
- **Reward:** 기본 run은 [`html/reward.js`](html/reward.js)의 `qwopRunReward` / RUN TASK 구역, H·V·margin은 [`configs/games/qwop_env.json`](../../configs/games/qwop_env.json).
  Python task는 [`html/reward.py`](html/reward.py)의 `# === task ===` 구역이다.

| task | 수정할 곳 |
|---|---|
| run (기본) | reward.js `qwopRunReward` / RUN TASK |
| completion_distance | `completion_distance_episode_target`, `completion_distance_frame_reward` |
| bounded_progress | `BOUNDED_*`, `bounded_frame_reward`, `bounded_episode_return` |
| landing_dense | `LANDING_*`, `landing_finish_potential`, `landing_frame_reward`, `landing_episode_return` |
| completion_priority | `PRIORITY_*`, `priority_frame_reward`, `priority_episode_return` |
| progress / completion_time | reward.js `qwopFrameReward` |

- replay 계열 preset(SAC/FlashSAC/FastTD3)은 선택한 관측 차원을 쓰지만 모델 크기 제한이 있다. 입력을 새로 설계할 때는 PPO/PQN부터 쓴다.

## 실행

```powershell
flashgame-rl fetch-qwop
flashgame-rl train --game qwop --algorithm ppo --total-timesteps 24000000 --seed 1
flashgame-rl train --game qwop --version flash --algorithm ppo --total-timesteps 24000000 --seed 1
flashgame-rl evaluate checkpoints/qwop/html/best.pt --output evaluation.json
```

## 더 보기

- [QWOP MDP: 프레임 순서, 관측 인덱스 전체, task별 보상](../../docs/mdp/qwop.md)
- [QWOP Flash 환경: Ruffle/direct 실행, 원작 보존 범위](../../docs/mdp/qwop_flash.md)
- [관측 축소 검토](../../docs/mdp/qwop_observation_review.md) · [원본 게임 녹화](../../docs/QWOP_RECORDING.md)
- [환경 전체 구조](../README.md)
