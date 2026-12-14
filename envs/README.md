# 환경 구조

`envs/`는 게임을 강화학습 과제로 만든다. 무엇을 관측하고(state), 어떤 행동을 받고, 어떤 보상을 주고, 언제 끝내는지를 여기서 정한다.
게임 자체를 실행하는 코드(원본 엔진, 물리 simulator, 실행기)는 [`games/`](../games)에 있다.

**게임별 설명**(게임 구성, 목표, MDP, 최고 모델과 영상)은 각 게임 폴더의 README에 있다.

| 게임 | 게임 ID | 문서 | 게임 실행 코드 |
|---|---|---|---|
| 황새 걷기 | `walk-the-stork` | [walk_the_stork/README.md](walk_the_stork/README.md) | [games/walk_the_stork](../games/walk_the_stork) (Python simulator) |
| 고군분투 | `struggling` | [struggling/README.md](struggling/README.md) | [games/struggling](../games/struggling) (Python simulator) |
| QWOP | `qwop` (`html`, `flash`) | [qwop/README.md](qwop/README.md) | [games/qwop](../games/qwop) (원본 HTML5 JS / 원본 SWF) |
| 피카츄 배구 | `pikachu-volleyball` | [pikachu_volleyball/README.md](pikachu_volleyball/README.md) | [games/pikachu_volleyball](../games/pikachu_volleyball) (원본 JS, CUDA) |
| CLOP | `clop` | [clop/README.md](clop/README.md) | [games/clop](../games/clop) (원본 Nape: native C++ / Node / Ruffle) |
| Dad 'n Me | `dadnme` | [dadnme/README.md](dadnme/README.md) | [games/dadnme](../games/dadnme) (headless AVM1 엔진) |
| Fancy Pants Adventures | `fancypants` | [fancypants/README.md](fancypants/README.md) | [games/fancypants](../games/fancypants) (headless AVM1 엔진) |
| 슈의 라면가게 | `ramen` | [ramen/README.md](ramen/README.md) | [games/ramen](../games/ramen) (MDP) + [games/kflash](../games/kflash) (공용 AVM1 엔진) |
| 고향만두 만들기 | `mandu` | [mandu/README.md](mandu/README.md) | [games/mandu](../games/mandu) (MDP) + [games/kflash](../games/kflash) (공용 AVM1 엔진) |
| 눈빛보내기 | `nunbit` | [nunbit/README.md](nunbit/README.md) | [games/nunbit](../games/nunbit) (MDP) + [games/kflash](../games/kflash) (공용 AVM1 엔진) |
| 죽림고수 | `jukrim` | [jukrim/README.md](jukrim/README.md) | [games/jukrim](../games/jukrim) (MDP) + [games/kflash](../games/kflash) (공용 AVM1 엔진) |
| 줌마의 고기굽기 | `gogi` | [gogi/README.md](gogi/README.md) | [games/gogi](../games/gogi) (MDP) + [games/kflash](../games/kflash) (공용 AVM1 엔진) |
| 레모네이드 팔기 | `lemonade` | [lemonade/README.md](lemonade/README.md) | [games/lemonade](../games/lemonade) (MDP) + [games/kflash](../games/kflash) (공용 AVM1 엔진) |

`flashgame-rl list`가 등록된 게임과 관측·행동 차원을 보여 준다.

## 폴더 구성

```text
envs/
├── interfaces.py        # 확장 계약: GameSpec, GameDefinition, BatchEnvironment, StepBatch
├── registry.py          # 게임 등록, version, 설정 해결, make / make_vector / make_tensor_env
├── adapters.py          # 공통 tensor ↔ Gymnasium scalar / vector 변환
├── walk_the_stork/      # README, env.py, state.py, reward.py
├── struggling/          # README, env.py, state.py, reward.py
├── qwop/                # README; 한 게임, 두 version
│   ├── html/            #   기본 version: env, state, reward(.py/.js), tasks, backends, native_state.js
│   └── flash/           #   원본 SWF: config, env, state, evaluate
├── pikachu_volleyball/  # README, env, state, reward, config, 상대·self-play·평가, CUDA
├── clop/                # README, env, state, config, evaluate, gpu_env
├── dadnme/              # README, env, config, evaluate
├── fancypants/          # README, env, config, evaluate
├── kflash/              # README; 아래 여섯 게임이 같이 쓰는 env, config, evaluate
└── ramen/ mandu/ nunbit/ jukrim/ gogi/ lemonade/   # 게임마다 README (MDP는 games/<id>/game.cjs)
```

게임 폴더의 파일은 역할이 정해져 있다. 게임마다 필요한 것만 둔다.

| 파일 | 역할 |
|---|---|
| `env.py` | 배치 환경(`BatchEnvironment`)과 게임 정의(`GameDefinition`): episode, reset, 종료, 통계 |
| `state.py` | 모델 입력: 항목, 순서, 정규화 |
| `reward.py` | 보상 수식 |
| `config.py` | 과제 설정(dataclass). learner 하이퍼파라미터와 분리한다 |
| `evaluate.py` | 원래 시작 상태에서의 평가 |
| `README.md` | 게임, 목표, MDP, 최고 모델 |

AVM1 엔진에서 도는 게임(Dad 'n Me, Fancy Pants, 라면가게·고향만두·눈빛보내기·죽림고수·고기굽기·레모네이드)은 관측과 보상을 엔진 쪽 JavaScript(`games/<id>/env_core.cjs`, `game.cjs`)에서 계산한다.
엔진 안에서 한 번에 계산하는 편이 빠르기 때문이다. 이 경우 `envs/<game>/`에는 설정과 배치 연결만 있다. 여섯 한국 게임은 이 연결을 [`envs/kflash/`](kflash/README.md) 하나로 같이 쓴다.

## 공통 계약

모든 게임이 같은 학습·평가 코드를 쓰도록 다음을 지킨다.

- **배치 우선.** 게임은 `BatchEnvironment`로 여러 환경을 한 번에 진행한다. Gymnasium의 scalar 환경(`make`)과 NumPy vector 환경(`make_vector`)은
  [`adapters.py`](adapters.py)가 이 배치 위에 만든다. Torch API(`make_tensor_env`)는 `StepBatch`를 그대로 돌려준다.
- **`terminated`와 `truncated`를 구분한다.** 게임의 실제 끝(사망, 클리어, 과제의 고유 시간 제한)은 `terminated`이고 bootstrap 값이 0이다.
  바깥에서 자른 시간 제한은 `truncated`이고 마지막 관측으로 bootstrap한다. 게임마다 무엇이 어느 쪽인지는 각 README의 MDP 표에 있다.
- **same-step autoreset.** vector/tensor 환경은 끝난 행을 같은 step에서 reset한다. 반환 관측은 새 episode의 것이고,
  끝난 episode의 마지막 관측은 `final_obs`(Gymnasium은 `info['final_obs']`)로 따로 받는다. scalar 환경은 직접 reset해야 한다.
- **원래 시작 상태.** reset은 원본 게임의 시작(또는 실제 메뉴 통과)이다. 학습 편의를 위해 상태를 주입하지 않는다.
- **관측은 float32**, 물리는 게임의 원래 정밀도(대부분 float64)로 계산한다.
- **할인율 γ는 learner 설정**이다. 게임의 일부가 아니다.
- **version.** 한 게임의 다른 판은 게임 ID 하나에 version으로 둔다(`--game qwop --version flash`).
  기본 version은 ID를 그대로 쓰고, 다른 version은 내부에서 `<game>/<version>`(예: `qwop/flash`)으로 저장한다.

자세한 API와 episode 경계는 [API 문서](../docs/API.md)에 있다.

## State / Reward 바꾸기

1. 해당 게임 README의 "수정하기" 절에서 고칠 파일과 함수를 찾는다.
2. 고친 뒤 Python 프로세스를 새로 시작한다. 관측 공간과 PPO/PQN의 입력 차원은 state 정의에서 자동으로 정해지므로 다른 곳의 숫자를 맞출 필요가 없다.
3. 기존 checkpoint는 이전 입력의 차원·순서·스케일을 전제로 한다. 새 state에는 새 run으로 학습한다.
   checkpoint는 저장할 때의 관측·과제 설정을 함께 저장하므로, 예전 checkpoint의 평가·재개는 예전 정의를 쓴다.
4. 확인:

```powershell
python -m unittest tests.test_task_editing -v
python -m tools.benchmark.export_mdp_examples
```

`tests.test_task_editing`은 state 선택과 reward를 실제로 바꿔서 공간·학습·checkpoint·평가가 따라오는지 검사한다.

## 새 게임 추가

`env.py`에 `GameDefinition`과 `BatchEnvironment`를 구현하고 `register_game()`으로 등록한다. 중앙 코드의 분기를 고치지 않는다.
[확장 안내](../docs/EXTENDING.md)와 실행 가능한 [예제](../examples/extending.py)를 참고한다. 새 게임의 폴더에도 README를 둔다.
