# 새 게임·모델·알고리즘을 추가하는 방법

현재 확장은 **ABC(추상 클래스) + registry(등록소) + factory(생성 함수)**로 연결된다. 새 클래스를 작성하고 등록하면 공개 API·Gymnasium 등록·CLI가 해당 구성 요소를 찾는다. 구현 없이 추상 클래스를 만들면 Python이 생성 시점에 거부한다. 이름이 겹치면 기존 구현을 덮어쓰지 않고 오류를 낸다.

핵심은 각 영역의 계약을 명확히 하는 것이다. 게임은 물리와 task 전이, 모델은 순전파와 feature, 알고리즘은 target/loss/update를 담당한다. rollout과 replay는 서로 다른 lifecycle이므로 서로 다른 추상 learner 클래스를 제공한다.

기존 게임의 관측/보상만 고치려면 [task 편집 안내](../envs/README.md)의 state.py/reward.py를 수정한다. 새 factory를 추가할 필요가 없다.

## 1. 인터페이스 지도

| 인터페이스 | 파일 | 구현할 것 |
|---|---|---|
| GameDefinition | [envs/interfaces.py](../envs/interfaces.py) | spec, resolve_config, create_batch; 필요 시 spaces/dimensions/evaluate |
| BatchEnvironment | [envs/interfaces.py](../envs/interfaces.py) | reset, step, close; 종료 전 관측 조회 |
| BaseModel | [models/interfaces.py](../models/interfaces.py) | forward |
| FeatureModel | 같은 파일 | forward_features; 필요 시 diagnostic_activations |
| QNetwork | 같은 파일 | forward_with_representation |
| ActorCriticModel | 같은 파일 | get_value, get_action_and_value, get_action_value_and_representations |
| ModelDefinition | 같은 파일 | name, supported_algorithms, build; replay용 build_networks |
| RolloutAlgorithm | [algorithms/interfaces.py](../algorithms/interfaces.py) | act, record_outcomes, compute_returns, learn |
| ReplayAlgorithm | 같은 파일 | update |
| AlgorithmDefinition | 같은 파일 | name, supported_games, default_model, create, train_main; 평가용 evaluate_main |

```mermaid
flowchart LR
    GD[GameDefinition] --> BE[BatchEnvironment]
    BE --> TE[TensorEnv]
    TE --> GE[Gymnasium scalar / vector]
    MD[ModelDefinition] --> NW[model / actor / critic / targets]
    NW --> AD[AlgorithmDefinition.create]
    TE --> TR[rollout or replay trainer]
    AD --> TR
```

추상 클래스는 구현해야 할 메서드를 강제한다. 텐서 모양·수치·종료 의미까지 증명하는 기능은 아니므로 행동열 대조와 API 테스트도 필요하다. 같은 메서드 이름이 있어도 recurrent model의 hidden state처럼 추가 계약이 필요한 모델을 자동으로 지원한다고 보지는 않는다.

## 2. 새 게임: 한 batch 구현에서 세 API 만들기

1. `games/<game>/simulator`에 물리와 이벤트를 둔다. 이 영역에서 learner/model/TensorBoard를 import하지 않는다.
2. `envs/<game>/`에 `env.py`, `state.py`, `reward.py`, `__init__.py`를 만든다. `env.py`의 BatchEnvironment가 관측·보상·종료·reset을 조합하며, 수정하기 쉬운 관측/보상 계산은 각각 state.py/reward.py에서 가져온다. 별도의 scalar 물리를 복제하지 않는다.
3. GameDefinition의 spec에 ID·기본 관측 차원·행동 수를, resolve_config에 기본 task와 검증을, create_batch에 생성 경로를 둔다.
4. `flashgame_rl.register_game(MyGame())`로 등록한다.

```python
from envs.interfaces import GameDefinition, GameSpec
import flashgame_rl

class MyGame(GameDefinition):
    spec = GameSpec('my-game', 'FlashGameRL/MyGame-v0', 12, 4, 'swf')
    on_policy_algorithms = ('pqn', 'ppo')  # 호환성을 검사한 경우에만 선언

    def resolve_config(self, config=None, *, task=None, **overrides):
        # 게임 전용 dataclass를 생성·검증하고 config.game='my-game'을 반환
        ...

    def create_batch(self, config, num_envs, device, *, seed=None, autoreset=True):
        return MyBatch(config, num_envs, device, seed=seed, autoreset=autoreset)

flashgame_rl.register_game(MyGame())
# make / make_vector / make_tensor_env / gym.make 모두 같은 등록을 사용
```

위 코드는 계약을 보여주는 skeleton이며 `MyBatch`와 config는 구현해야 한다. **완성된 실행 예제**는 [examples/extending.py](../examples/extending.py)의 CounterConfig/CounterBatch/CounterGame이다. EnvConfig에 새 게임 전용 필드를 계속 추가할 필요 없이 별도의 dataclass를 쓸 수 있다. 공개 환경 API에서 config가 가져야 할 최소 항목은 `game`, `validate()`, `to_dict()`다.

기본 spaces는 float32 flat Box와 Discrete다. 다른 action/observation space가 필요하면 GameDefinition.spaces를 override한다. 공통 scalar/vector 어댑터와 tensor의 Box 행동 shape/dtype 경로가 있다. 관측을 `.detach()`하여 NumPy로 변환하는 현재 어댑터는 **tensor 관측**을 전제로 하므로 Dict/Tuple 관측은 별도 adapter 확장이 필요하다. 기존 PQN/PPO 공통 runner는 **flat Box + Discrete**만 지원하며 다른 공간은 알고리즘/runner도 구현해야 한다.

BatchEnvironment의 반환은 StepBatch다. 새 게임은 편의 생성 함수를 쓸 수 있다.

```python
from envs.interfaces import StepBatch
result = StepBatch.from_transition(
    obs=returned_obs, rewards=rewards, terminated=terminated, truncated=truncated,
    final_obs=final_observations, episode_frames=frames_snapshot,
    episode_returns=return_snapshot, episode_success=success,
    transition_frames=actual_frames,
)
```

`obs`는 `(N,D)` float32, reward/종료/통계는 `(N,)`; 종료는 bool이다. `autoreset=True`이면 종료 행의 obs는 reset 관측이지만 final_obs는 **reset 전**이어야 한다. 통계도 reset 전 snapshot을 제공한다. 이 helper는 상태를 reset하거나 physics를 진행하지 않는다. episode_q/velocity/episode_distance 같은 legacy 지표에는 중립값을 채운다. 게임이 해당 지표를 가진다면 직접 채운다.

seed=None은 RNG를 이어 쓰고, 정수 seed는 게임 내부 RNG를 다시 설정한다. 전체 reset, 반환 배열의 소유권, 부분 종료, active_mask 지원 여부, 중복 close를 확인한다. active_mask 미지원 게임은 명확하게 거부한다. runtime 의존성은 create_batch 시점에 로드하고 close에서 자신이 만든 자원을 해제한다.

## 3. 기존 PPO/PQN을 새 게임에 적용

GameDefinition.on_policy_algorithms로 지원을 선언하면 새 게임에 [generic rollout runner](../training/extensions.py)를 사용할 수 있다. 이 runner는 PQNAgent/PPOAgent의 기존 Q(λ)/GAE/loss/update를 그대로 호출하며 게임별 raw state를 읽지 않는다. 등록된 spaces에서 차원을 해결한다.

```powershell
python -m training.train --plugin examples.extending --game extension-counter --algorithm pqn --model residual_q --total-timesteps 16 --num-envs 2 --num-steps 4 --num-minibatches 2 --hidden-size 16 --output runs/extension-counter/pqn_demo
python -m training.evaluate runs/extension-counter/pqn_demo/final.pt --plugin examples.extending
```

이 실행 예제는 reset·계약·확장 경로를 확인하기 위한 작은 가상 게임이며 세 benchmark 게임에 추가된 성능 비교 대상은 아니다. 명시적 output 디렉터리는 새 경로를 사용한다.

generic runner는 고정 rollout, decision당 1프레임, PPO/PQN을 지원한다. 모델 구조와 해결된 설정 출력, TensorBoard, 진단, 주기 평가·best/latest/final checkpoint·소스 hash·실패 상태를 저장한다. best 기준은 평가가 반환한 `selection_score`이며, 없으면 평균 return을 사용한다. 동률은 기존 것을 유지한다. 일반적인 resume, variable-duration rollout, complete-episode pilot은 지원하지 않는다. 예외적으로 QWOP `flash` version(`qwop/flash`)은 PPO 설정과 task가 같은 update 경계 checkpoint에서 backend를 이전할 수 있다. 모델·optimizer·진행 횟수를 복원하지만 환경은 새 episode로 시작하며, 이전 checkpoint에 RNG 상태가 없으면 그 상태도 복원하지 않는다. 기존 세 게임의 전문 runner와 PQN/PPO resume 범위는 유지한다.

선택적 `update_training_policy(model, iteration)` hook은 첫 reset 전(iteration=0)과
각 학습 update 후에 호출한다. self-play 게임은 이 hook에서 frozen 상대 정책을
갱신할 수 있다. `training_metadata()`의 JSON 값은 status에 저장된다.
피카츄배구는 이 경로를 사용하며 기존 게임은 이 hook을 구현할 필요가 없다.

게임별 평가 지표가 필요하면 GameDefinition.evaluate를 override한다. 기본 구현은 고정 seed, greedy 또는 random 정책으로 episode return/frames/success를 수집한다. 이 기본 평가에는 양의 `eval_max_steps`와 `eval_episodes`가 필요하다. 외부 평가 cap에 걸린 episode는 truncation으로 보고한다. 다른 action space의 정책은 평가 함수도 override한다.

## 4. 새 모델과 출력 계약

PQN 모델은 `(batch,action_dim)`의 Q 값을 반환하고 PPO는 logits와 value를 제공한다. feature 접근과 SIGReg용 signed representation은 구분한다. `QNetwork` 또는 `ActorCriticModel`을 상속하고 `ModelDefinition`에 factory를 등록한다.

```python
from models.interfaces import ModelDefinition
import flashgame_rl

class MyModelDefinition(ModelDefinition):
    name = 'my_q_model'
    supported_algorithms = ('pqn',)
    def build(self, config):
        return MyQNetwork(config['observation_dim'], config['action_dim'])

flashgame_rl.register_model(MyModelDefinition())
```

`--model my_q_model` 또는 `PQNConfig(model='my_q_model')`로 선택한다. registry는 선언한 알고리즘 호환성을 확인하고 네트워크를 learner에 주입한다. 모델 ID는 checkpoint config에 저장되므로 평가 시 같은 plugin을 로드하면 동일한 factory로 복원한다. 과거 PPO/PQN checkpoint에 model 항목이 없으면 기존 mlp를 선택한다. 같은 이름으로 다른 구조를 등록해 옛 checkpoint를 의미 없이 로드하지 않도록 이름을 안정적으로 관리한다.

SAC/Flash/TD3처럼 actor/critic/target이 여러 개면 ModelDefinition.build_networks에서 필요한 dict를 반환한다. `build`는 평가용 정책 하나를 생성한다. 기존 bundle 이름은 SAC `actor,q1,q2,t1,t2`, Flash/TD3 `actor,q`다. Flash의 특수 layer, TD3의 latent/정규화, target 생성 순서처럼 알고리즘이 요구하는 능력까지 충족해야 한다. 지원 선언만으로 임의 MLP가 Flash critic을 대체할 수 있는 것은 아니다.

기존 네트워크는 새 ABC를 따르면서 모듈·parameter 이름과 생성 순서를 유지한다. QWOP 전용 value bound는 task 출력 변환이 계속 주입된다. 기존 PQN LayerNorm 기본 on/PPO off와 learning rate/Kron 처리는 유지한다.

현재 진단은 FeatureModel.diagnostic_activations가 지정하는 ReLU의 입력/출력을 읽는다. 새 모델의 attribute가 `linear`가 아니어도 동작한다. 다른 activation이나 복수 branch의 통계는 정의를 명시하고 측정 경로를 확장한다. 256개 이하의 최근 rollout 표본을 쓰고 hooks, module mode, Torch RNG를 복원하며 기존 gradient/weight를 변경하지 않는다. 가중치 norm은 네트워크 전반에 적용할 수 있다.

## 5. 새 알고리즘: loss만이 아니라 수집 방식도 지정

rollout 알고리즘이면 RolloutAlgorithm, replay 알고리즘이면 ReplayAlgorithm을 상속한다. 전자의 act는 rollout 인덱스/관측과 PPO/PQN별 추가 인자를, 후자의 update는 해당 replay batch를 받는다. SAC의 entropy temperature, Flash 분포 Q, TD3 latent action과 같은 차이를 하나의 임의 signature로 숨기지 않는다.

AlgorithmDefinition에는 다음을 등록한다.

```python
class MyAlgorithmDefinition(AlgorithmDefinition):
    name = 'my_algorithm'
    supported_games = ('my-game',)
    default_model = 'my_q_model'
    def create(self, config, device, networks):
        return MyLearner(config, networks)
    def train_main(self):
        return my_training_cli()   # config 검증·rollout/replay·저장 책임
    def evaluate_main(self):
        return my_evaluation_cli()

flashgame_rl.register_algorithm(MyAlgorithmDefinition())
```

이후 공통 train CLI가 factory의 train_main을 실행한다. evaluate CLI는 checkpoint의 `config.algorithm`을 읽어 해당 evaluate_main에 위임한다. 새로운 optimizer schedule, replay schema, checkpoint 형식은 알고리즘의 runner에서 정하고 출력·재현 정보 계약을 함께 제공한다. PPO라고 이름만 바꿔 PPOConfig를 그대로 쓰면 기존 validator가 거부하므로 새 config도 구현한다.

완성된 ExampleAlgorithm/ExampleLearner/ExampleConfig는 [실행 예제](../examples/extending.py)에 있다. 이것은 extension 검사용의 작은 one-step Q-learning 코드이며 실제 연구 알고리즘과 구분한다.

```powershell
flashgame-rl list --plugin examples.extending
flashgame-rl train --plugin examples.extending --algorithm example_q --game extension-counter --total-timesteps 8 --output runs/extension-counter/example_demo
flashgame-rl evaluate runs/extension-counter/example_demo/final.pt --plugin examples.extending
```

## 6. Plugin 로드와 검증

plugin은 **Python import가 가능한 모듈**이며 import 시 register_game/register_model/register_algorithm을 호출한다. Python에서는 `import my_package.registration`, CLI에서는 반복 가능한 `--plugin my_package.registration`을 사용한다. train/evaluate/list 및 `python -m training.train/evaluate`가 같은 로드 규칙을 쓴다. 설치한 모든 패키지를 자동으로 실행하지 않고 지정된 모듈만 로드한다. 위 examples 모듈은 checkout에서 제공된다.

검증 순서는 ABC 구현 → 중복/미지원 등록 오류 → check_env → 같은 seed와 행동열의 scalar/batch=1 비교 → 부분 종료/final_obs → 고정 batch update → checkpoint 평가 순이다. 공간/출력 shape, 예외 시 close, 진단 후 mode/RNG/gradient 유지도 확인한다. 테스트에 실제로 네 번째 게임·별도 모델·새 알고리즘을 등록하고 CLI subprocess까지 실행하는 [test_extensions.py](../tests/test_extensions.py)가 있다.

```powershell
python -m unittest tests.test_extensions -v
```

세 게임의 물리 전이와 초기 모델은 이전 이관 baseline으로도 대조한다. 원본 archived 코드나 frozen run source를 extension 등록 대상으로 수정하지 않는다.
