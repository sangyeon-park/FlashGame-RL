# 환경 구조와 State / Reward 편집 안내

게임 하나의 환경 코드는 **한 폴더**에 모은다. 새 게임도 같은 구조를 사용한다.

```text
envs/
├── interfaces.py       # 확장 계약, GameSpec, StepBatch
├── registry.py         # 게임 등록, 설정 해결, 환경 생성
├── adapters.py         # 공통 tensor / Gymnasium scalar / vector 변환
├── walk_the_stork/
│   ├── env.py          # episode / reset / 종료 / 통계
│   ├── state.py        # 모델 입력 항목 / 순서 / 정규화
│   └── reward.py       # 보상 계산
├── struggling/         # 같은 세 파일
└── qwop/               # 한 게임, 두 version (--game qwop --version html|flash)
    ├── html/           # 기본 version: 원본 HTML5 (game ID qwop)
    │   ├── env.py          # backend / task 조합
    │   ├── state.py        # 모델 입력
    │   ├── reward.py       # Python 보상 / legacy value bounds
    │   ├── tasks.py        # 모든 보상 task의 episode 관리 / action repeat
    │   ├── backends.py     # Chrome / process / embedded / Node 배치 어댑터
    │   ├── native_state.js # 엔진 export (고정 통신 규격)
    │   └── reward.js       # 엔진에서 실행하는 native 보상
    └── flash/          # 원본 SWF (Ruffle / direct; 내부 ID qwop/flash)
        ├── config.py, env.py, state.py, evaluate.py
```

각 패키지의 `__init__.py`는 import와 배포에 필요한 파일이다. 기존의 별도 `tasks/`, `qwop_backends/`, `resources/` 폴더는 없앴다. JS 게임 실행 어댑터와 Node engine은 [games/qwop/html/runtimes](../games/qwop/html/runtimes)에 있다.

공통 세 파일은 게임이 늘어도 늘어나지 않는다. `env.py`, `state.py`, `reward.py`는 수정 목적이 다르므로 분리한다. QWOP의 추가 파일은 원본 JS 실행과 여러 기존 task에 필요한 것으로, 다른 게임에 복제할 템플릿이 아니다. 새 게임의 factory와 배치 환경은 `env.py`에서 `GameDefinition` / `BatchEnvironment`를 구현하고 `register_game()`으로 등록한다. [확장 예제](../docs/EXTENDING.md)를 참고한다.

게임별로 **파일을 분리하는 방식**을 사용한다. `state.py`는 모델에 전달하는 관측(state vector), `reward.py`는 Python task 보상 수식이다. QWOP 기본 run은 원본 엔진 값으로 계산하므로 `reward.js`의 RUN TASK 구역에 있다. 환경 파일은 이 정의를 호출하고 episode/reset/통계만 관리한다. scalar·vector·학습·평가가 같은 정의를 사용한다.

| 게임 | 모델 입력 state | reward function | 실제 물리 상태/전이 |
|---|---|---|---|
| 황새 걷기 | [walk_the_stork/state.py](walk_the_stork/state.py) | [walk_the_stork/reward.py](walk_the_stork/reward.py) | [physics.py](../games/walk_the_stork/simulator/physics.py) |
| 고군분투 | [struggling/state.py](struggling/state.py) | [struggling/reward.py](struggling/reward.py) | [engine.py](../games/struggling/simulator/engine.py) |
| QWOP (`html`) | [qwop/html/state.py](qwop/html/state.py) | [qwop/html/reward.py](qwop/html/reward.py); native task는 [reward.js](qwop/html/reward.js) | 원본 JS/Box2D와 [game adapter](../games/qwop/html/runtimes/adapter.js) |
| QWOP (`flash`) | [qwop/flash/state.py](qwop/flash/state.py) (html과 같은 253차원) | html run 보상과 같은 모양 ([config.py](qwop/flash/config.py)) | 원본 SWF를 Ruffle 또는 direct로 실행; [환경 문서](../docs/mdp/qwop_flash.md) |
| 피카츄배구 | [pikachu_volleyball/state.py](pikachu_volleyball/state.py) | [pikachu_volleyball/reward.py](pikachu_volleyball/reward.py) | 고정 원본 JS와 [simulator.mjs](../games/pikachu_volleyball/simulator.mjs) |

피카츄배구의 설정은 `pikachu_volleyball/config.py`, 고정 상대 풀은
`opponents.py`, 좌우/서브별 평가는 `evaluate.py`에 있다.
[게임 문서](../docs/mdp/pikachu_volleyball.md)에 관측 36개와 reset 규칙을 설명한다.

## 1. State 수정

### 황새 걷기

`FEATURES`가 출력 순서와 포함 항목을 정한다. `encode()`의 values가 각 값의 계산/정규화다.

```python
# q를 모델 입력에서 제외하는 예; 물리의 q는 그대로 계산된다.
FEATURES = ('(b+180)/360', 'v/divisor')
```

새 항목은 encode의 values에 계산을 추가하고 FEATURES에 이름을 넣는다. `INITIAL_STATE`는 원래 reset의 물리 `(b,v,q)` 순서다. 이 초기값은 환경과 단일 평가 모두 사용한다. 물리 변수 자체의 의미/전이식을 바꾸려면 games의 physics.py도 같은 계약으로 수정한다.

### 고군분투

`SCALARS`에서 숫자 항목의 포함/순서를, `GROUPS`에서 관측 블록을 정한다. `encode()`의 scalars/groups에서 수식을 수정한다.

```python
SCALARS = ('(y-365)/365', 'dy/45')
GROUPS = ('scalars', 'mode', 'blocks', 'queue')
```

원래 값은 167차원이다. 관측에서 포즈·큐 등을 빼도 내부 simulator의 해당 상태를 삭제하지는 않는다. 생존/로프 전이와 점수 정보의 충분성은 [MDP 문서](../docs/mdp/struggling.md)를 참조한다. BLOCK_SLOTS/QUEUE_SLOTS는 물리 배열 규격을 설명하는 값이므로 관측을 줄일 때 임의로 줄이는 옵션은 아니다. 배열 표현을 바꾸려면 encode와 feature_names를 함께 맞춘다.

### QWOP

`FEATURES`는 이름 기반 포함/순서, `SCALES`는 native 정규화 후 추가 배율이다. 모든 원본 필드의 이름은 `NATIVE_FEATURES`에서 확인한다.

```python
FEATURES = ('torso.x/1000', 'torso.vx/20', 'torso.angle/pi', 'QDown')
SCALES = {'torso.vx/20': 2.0}
```

새 계산 값은 같은 파일의 derived_features에서 정의한다.

```python
def derived_features(native):
    return {'torso.speed': (native[:,5].square()+native[:,6].square()).sqrt()}
# FEATURES에 'torso.speed'도 넣는다.
```

QWOP은 **원본 엔진 export 288차원 → 보상 task → 모델 state 인코딩 253차원** 순서다. reward는 모델 입력과 별도로 원본 엔진 상태를 읽으므로 모델 state 순서를 바꿔도 reward 계산이 함께 바뀌지 않는다. Chrome·Node·embedded는 같은 [native_state.js](qwop/html/native_state.js)로 엔진 값을 export한다. 기본 모델 입력에서는 키 4개, 몸체 각도의 sin/cos 28개, 평평한 바닥 타일 x 3개를 제외한다. 일반적인 입력 선택/스케일 수정은 Python state.py에서 한다. 신규 checkpoint는 선택한 입력 이름/순서를 저장하며, 기존 288차원 checkpoint의 평가·resume는 원래 배열을 사용한다. native_state.js의 288필드 규격을 바꾸는 작업은 통신 ABI 변경이므로 별도 runtime 수정이 필요하다.

현재 replay preset(SAC/Flash/TD3)은 선택한 관측 차원(기본 253)을 사용하며 배치·모델 크기 제한은 유지한다. legacy bounded-Q 출력은 원본 288차원 배열을 요구한다. 입력 차원을 새로 설계할 때는 우선 PPO/PQN을 사용하거나 호환 model/config를 함께 제공한다. 맞지 않는 preset은 학습 전에 거부한다.

## 2. Reward 수정

황새와 고군분투의 `frame_reward`를 고치면 된다. reward 크기만 바꾸는 경우에는 environment JSON의 alive_reward/death_reward를 바꿔도 된다.

- 황새: `terminated`, config, 다음 물리 state `(b,v,q)`, 현재 actions를 받는다. vector에서는 float32 reward, 기존 단일 평가에서는 float64 누적을 사용한다.
- 고군분투: `dead`, `success`, config, 전이 후 simulator state와 actions를 받는다. y/dy/mode/rope/level/coin_score 등을 사용할 수 있다.
- QWOP: 기본 run은 reward.js에서 원본 몸체와 모터 값을 읽는다. H·V·margin은 기본 설정 JSON에서 바꾼다. 기존 Python task는 reward.py에 상수·frame 보상·episode 목표/보고 수식을 모았다. 각 `# === task ===` 구역이 수정 위치다. wrapper 파일은 episode 변수와 reset을 관리한다.

| QWOP task | 수정할 함수/구역 |
|---|---|
| run (기본) | reward.js의 qwopRunReward / RUN TASK 구역; H·V·margin은 configs/games/qwop_env.json |
| completion_distance | completion_distance_episode_target, completion_distance_frame_reward |
| bounded_progress | BOUNDED_* 상수, bounded_frame_reward, bounded_episode_return |
| landing_dense | LANDING_* 상수, landing_finish_potential, landing_frame_reward, landing_episode_return |
| completion_priority | PRIORITY_* 상수, priority_frame_reward, priority_episode_return |
| progress / completion_time | reward.js의 qwopFrameReward |

QWOP의 learning reward와 episode 보고 점수의 단위가 다른 task는 frame_reward와 episode_return을 함께 확인한다. timeout의 terminal 여부는 reward가 아니라 task 종료 계약이며 환경/config에 남아 있다. 자세한 공식과 예시는 [QWOP MDP](../docs/mdp/qwop.md)에 있다.

## 3. 변경 후 확인

state.py를 바꾸고 Python 프로세스를 새로 실행하면 public observation_space와 PPO/PQN의 입력 차원이 정의에서 자동으로 해결된다. state 파일을 여러 곳에서 같은 숫자로 맞출 필요가 없다. 기존 checkpoint는 이전 입력 차원·순서·스케일을 전제로 하므로 새 state에는 새 run을 만든다. 현재 QWOP 기본 관측은 253차원이고 기본 보상은 run이다. 기존 checkpoint는 저장된 관측·task를 유지한다.

```powershell
python -m unittest tests.test_task_editing -v
python -m tools.benchmark.export_mdp_examples
```

task editing 테스트는 실제로 state 선택과 reward를 바꿔서 공간·학습·checkpoint·평가가 따라오는지 검사한다. QWOP에서 관측을 재배치한 뒤 보상과 종료 전 관측이 보존되는지도 확인한다. [전체 MDP](../docs/mdp/README.md)와 [새 구성 요소 확장](../docs/EXTENDING.md)도 함께 참고한다.
