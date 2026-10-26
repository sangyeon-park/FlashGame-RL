# FlashGame-RL API

세 API는 같은 게임 전이와 task 정의를 사용한다. 게임 ID는 `walk-the-stork`, `struggling`, `qwop`, `pikachu-volleyball`이다.

| 생성 함수 | reset | step | 데이터 |
|---|---|---|---|
| `flashgame_rl.make(game, ...)` | `(obs, info)` | `(obs, reward, terminated, truncated, info)` | NumPy, 단일 Gymnasium Env |
| `flashgame_rl.make_vector(game, num_envs, ...)` | `(obs, infos)` | 위 반환값의 배치 | NumPy, Gymnasium VectorEnv |
| `flashgame_rl.make_tensor_env(game, num_envs, device, ...)` | 관측 tensor | `envs.interfaces.StepBatch` | Torch, 학습용 직접 배치 |

`config`는 EnvConfig·dict·JSON 경로를 받는다. 추가 keyword는 환경 설정 override이며 QWOP는 `task`, `qwop_workers`, `qwop_worker_mode`, `qwop_backend`를 제공한다. `device`는 tensor/vector API에서 지정한다. 단일 환경은 CPU다.

## 게임과 공간

| 게임 | 관측 | 행동 | 기본 task |
|---|---:|---|---|
| walk-the-stork | 3 | Discrete(3): 왼쪽/무입력/오른쪽 | 생존 +0.01, 낙하 -1 |
| struggling | 167 | Discrete(2): 버튼 뗌/누름 | 생존 +0.01, 사망 -1, 일반 모드 종료 |
| qwop | 253 | Discrete(16): Q/W/O/P의 4-bit mask | run |
| pikachu-volleyball | 36 | Discrete(18): 자기 코트가 왼쪽인 방향 × 강타 | 랠리 득점 +1 / 실점·시간초과 -1 |

피카츄배구는 별도 `PikachuConfig`/dict/JSON 경로를 받으며 기본 `backend="node"`는 Node.js에서 고정 원본
JavaScript를 실행한다. 선택형 `backend="cuda"`는 tensor/vector API의 CUDA device에서 물리와 reset을
계산한다. 지원 상대·RNG 차이는 [GPU 문서](GPU_SIMULATION.md)에 있다. 오른쪽 관측과 정책 행동만 좌우 반전하고 실제 side를 유지한다.
기본 reset은 위치 변동 없이 원작 시작 상태를 사용한다. 관측 정규화와 좌우 구분, self-play, 평가 범위는
[피카츄배구 문서](mdp/pikachu_volleyball.md)를 참조한다. Gymnasium ID는
`FlashGameRL/PikachuVolleyball-v0`이고 PPO 학습을 지원한다.

신경망 관측은 float32이고 물리는 기본 float64다. 기존 관측을 clip하지 않으므로 Box는 무한 경계를 허용한다. 네 환경은 상태 관측이며 렌더링 모드는 현재 None만 지원한다. QWOP는 이 벤치마크에 포함된 HTML5 비교 게임이며 Chrome에서 원본 JavaScript/Box2D를 실행한다. 고군분투 RNG는 원본 분포를 모델링하는 독립 RNG다.

## 종료와 자동 reset

단일 환경은 종료 관측을 반환한 뒤 명시적 reset을 요구한다. 벡터 환경은 same-step autoreset이며 종료한 행의 반환 obs는 새 episode 관측이다. `info['final_obs']`와 `info['_final_obs']`로 종료 관측과 유효 행을 읽는다. `final_info`에도 유효 mask가 있다. 배열은 후속 step이 변경하지 않는 독립 저장 공간이다.

QWOP 유한 task의 고유 horizon 실패는 `terminated=True`와 `termination_reason='task_timeout'`이다. 이전 내부 구현에서 truncated로 기록하면서 bootstrap을 0으로 하던 처리를 공개 API에서는 terminal로 표현한다. 추가 외부 시간 제한은 Gymnasium TimeLimit wrapper를 사용한다. 공개 tensor 배치에도 같은 종료 의미를 적용한다.

Torch batch의 필드는 관측·보상·종료·종료 전 관측, episode frames/returns/score/success, 전이 frame 수 등이다. `final_observations(result)`는 종료 전 관측을 조회한다. QWOP tensor backend는 `active_mask`로 비활성 world를 정지할 수 있다. 현재 황새/고군분투 batch에는 active_mask를 적용하지 않는다.

## seed와 자원 해제

단일 환경은 `reset(seed=...)`, vector/tensor도 같은 seed 인자를 지원한다. seed=None은 RNG를 다시 초기화하지 않는다. tensor 환경 생성 시 seed를 지정할 수도 있다. 사용 후 반드시 close한다. close는 반복 호출해도 안전하다. QWOP는 생성 시에만 Chrome/Node/embedded 의존성을 읽고 자신이 생성한 브라우저·physics process를 종료한다.

Gymnasium ID는 `FlashGameRL/WalkTheStork-v0`, `FlashGameRL/Struggling-v0`, `FlashGameRL/QWOP-v0`다. 먼저 `import flashgame_rl`을 실행하면 등록된다. `gym.make_vec`는 등록된 고속 vector 구현도 사용할 수 있다.

## 구성 요소 경계와 확장

- `games`: 원본 자산·출처·게임 물리·고유 이벤트. 모델과 learner를 import하지 않는다.
- `envs`: 관측·행동·보상·horizon·reset과 Gymnasium/배치 adapter.
- `models`: 순전파와 feature/정책/value/Q head. task 출력 변환은 factory가 주입한다.
- `algorithms`: rollout/replay buffer, target/loss, optimizer update. 초기 네트워크는 모델 factory에서 주입받는다.
- `training`: registry 조합, 학습·평가·진단·checkpoint·TensorBoard.
- `runtime`: 물리 process, memory gate, 실행 수명주기와 소스 snapshot.

구체적인 추상 클래스, 등록 함수, 실행 가능한 새 게임·모델·알고리즘 예제는 [확장 안내](EXTENDING.md)를 참조한다. GameDefinition/BatchEnvironment, ModelDefinition과 모델 capability, AlgorithmDefinition 및 rollout/replay learner를 사용한다. plugin 모듈을 import하거나 CLI에 `--plugin module.name`을 지정하면 등록이 적용된다.

게임의 상세 상태·관측·행동·보상·전이 예시는 [게임별 MDP 문서](mdp/README.md)에 있다.

## State·reward 수정 위치

[task 편집 안내](../envs/README.md)의 게임별 표에서 state.py/reward.py를 연다. scalar/vector/tensor 및 학습·평가가 같은 정의를 사용한다. QWOP은 native export와 모델 관측을 분리하며, policy feature 선택/순서/추가 스케일은 state.py에서 수정한다. 관측 차원은 정의에서 자동으로 해결한다.
