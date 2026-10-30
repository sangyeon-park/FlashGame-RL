# CLOP Flash 학습 환경

게임 ID는 `clop`, Gymnasium ID는 `FlashGameRL/CLOP-v0`이다. 기본값 `backend=native`는 당시 Nape m10.1-r8 소스와 SWF에서 추출한 장면·Horse 제어를 Haxe 2.10 C++/hxcpp로 컴파일한 worker다. 같은 행동열에서 `direct`와 모든 반환 배열이 비트 단위로 일치했고 128환경·6 worker 환경 처리량이 약 3.5배다([네이티브 실행 기록](../comparisons/clop_native_20261030.md)). `backend=direct`는 같은 Nape 소스를 고정 컴파일하고 Horse·PhysicsData·Effector를 변환해 Node에서 직접 실행한다. Flash의 수치 계산을 재현하고 Ruffle 원본과 유한 궤적으로 비교한 경로이며, native 대조 기준과 장면 export에 쓰인다. `backend=ruffle`은 공식 SWF 안의 Nape를 실행하는 검증 기준으로 유지한다. `backend=direct-cuda-controls`는 다리 제어만 CUDA에서 계산하는 시험 옵션이며 충돌·관절 물리는 CPU에서 실행한다.

`backend=cuda-nape`는 충돌·유체·모든 관절·적분·콜백·다리 제어·보상·관측을 GPU에서 실행하는 별도 시험 경로다. 초기 객체 그래프를 CPU에서 한 번 생성한 뒤 GPU에 올리고, reset과 임시 객체 회수도 GPU에서 수행한다. 원본 Nape 명령을 GPU 실행기로 해석하는 방식으로, 현재 CPU보다 느려 기본값으로 사용하지 않는다. [전체 GPU 구현·검증·속도](../comparisons/clop_full_gpu_20261030.md)를 참고한다.

## 원본과 재현

- 공식 게임: <https://www.foddy.net/CLOP.html>
- 다운로드: <https://www.foddy.net/legacy/CLOP.swf>
- SHA-256: `d99b9109f1c9a18573c9593d6b330db15708faa1367ff3b97a0af80aa30c2bc0`
- 원본·추출 코드·생성 SWF·해시 기록은 `games/clop/assets/`에 저장하고 Git 및 wheel에서는 제외한다.
- `python -m games.clop.build` 또는 `flashgame-rl fetch-clop`으로 다운로드와 bridge 빌드를 재현한다. 원본 파일의 해시가 다르면 중단한다.
- Windows, `pywin32`(`pip install -e ".[clop]"`), Ruffle desktop 및 FFDec/JRE가 필요하다. FFDec 기본 경로는 `.proof-deps/ffdec`, 다른 위치는 `--tools PATH`로 지정한다. Ruffle 경로는 기존 QWOP Flash와 같은 `runtime.paths.resource_path('RL/emulator/ruffle.exe')`를 사용한다.
- 원본 저작권은 Bennett Foddy 등 원권리자에게 있다. 이 저장소는 다운로드된 게임이나 추출된 원본 소스를 배포하지 않는다.

직접 실행 빌드는 `python -m games.clop.prepare_direct`이다. `flashgame-rl fetch-clop`은 원본·Ruffle 기준 SWF·직접 실행 자산과 기본 native worker(`python -m games.clop.prepare_native`, 고정 hxcpp·w64devkit GCC를 `.proof-deps/clop-native`에 준비)까지 함께 준비한다. Nape m10.1-r8과 Haxe 2.10 Windows 바이너리는 SHA-256으로 고정한다. Node.js 18+와 Koffi 3.3.3/Windows CRT 수학 연결부를 사용한다. Koffi는 기존 로컬 복사본을 복사하거나, 없으면 npm으로 고정 버전을 로컬 자산 폴더에 준비한다. `assets/direct_provenance.json`에 원본, 의존성, 생성 파일 및 구현 소스 해시를 저장한다. 기본 설정은 CPU worker 6개이며 환경 수보다 많은 프로세스를 만들지는 않는다. 체크포인트는 저장된 backend를 그대로 쓰므로 기존 `direct` 학습의 평가·재개는 direct로 실행된다. backend 필드 없는 예전 체크포인트 설정은 `ruffle`로 읽어 실행 출처를 보존한다.

직접 실행에서는 원본 Flash의 `0x5f3759df` 역제곱근과 float32 비트 재해석, 유한 infinity 상수, 정수·불리언 필드 기본값, Windows CRT 함수를 재현한다. 일반 JavaScript Nape 빌드의 sqrt로 대체하면 접촉 궤적이 달라졌다. Haxe 2.10의 JavaScript 조건식 괄호 문제는 같은 식을 지역 변수에 대입하는 방식으로 우회한다. 최신 Nape로 바꾼 구현이 아니다. 이 소스 선택과 수치 호환의 검증은 [직접 실행·GPU 시험 기록](../comparisons/clop_direct_gpu_20261030.md)에 있다.

## 시뮬레이션과 원작 보존

게임은 화면의 **왼쪽**, 음의 x 방향으로 진행한다. 초기 Horse는 원래 생성자 `new Horse(210,110,space)`로 생성하며 학습 시작 상태를 주입하지 않는다. 지형은 원본 `PhysicsData.createBody("piecesofground")`, 위치 `(-3187,373)`를 사용한다. 중력은 `(0,270)`, broadphase는 `SWEEP_AND_PRUNE`이다.

원본 `PlayState.update` 순서를 유지한다.

1. 시간·전방 키 카운터·Lame Horse Mode·충돌/목표 조건을 처리한다.
2. Nape `space.step(1/480,17,7)`을 8회 실행한다.
3. `super.update()`를 통해 원본 `Horse.update()`를 실행한다. 키의 누름/뗌 전이와 effector를 업데이트하고 다음 물리 업데이트의 모터 속도를 설정한다.

따라서 입력의 모터 효과는 다음 게임 업데이트의 물리에 반영된다. QWOP의 시간 상수를 재사용하지 않는다. 물리 시간은 업데이트당 `8/480 = 1/60초`이다. 원본 Flixel은 `uint _step = 1000/60`으로 저장하므로 `FlxG.elapsed`는 **0.016초**이다. 원작 표시 시간·stand timer와 물리 시간을 구분하며, 표시 시간을 임의로 1/60초로 고치지 않는다. 원본 Flash 렌더링 프레임과 학습 업데이트도 같은 개념이 아니다.

수정 클래스는 `FlxGame`, 입력 `Input`, `PlayState`, `Horse` 네 개다. FlxGame의 벽시계/개인 키보드 이벤트를 동기식 소켓 통신으로 대체하고, Input에 H/J/K/L 마스크 주입 함수를 추가한다. Horse에는 읽기 접근자만 추가한다. 원본 Nape, PhysicsData, Effector와 Horse의 제어 수식은 유지한다. PlayState의 자동 재시작 지연 호출을 제거하고, 목표 도착의 결과 화면 지연 대신 도착 플래그를 노출한다.

Ruffle은 전환하지 않는 별도 Windows desktop에서 실행한다. 고정된 worker마다 여러 독립 PlayState/Nape Space를 유지한다. inactive 행은 물리, 시간, 입력 카운터를 진행하지 않는다. `close()`는 이 환경이 소유한 Ruffle과 desktop을 해제하며 여러 번 호출할 수 있다. 렌더링과 원본 영상 녹화는 이 학습 인터페이스의 기능이 아니다.

직접 실행은 고정된 Node worker마다 독립 Nape Space를 유지한다. Horse의 신체·관절 생성과 effector·모터 계산식을 사용하고, 음향·스프라이트 갱신을 생략한다. 지형, 유체, 접촉 콜백, 입력 전이, 목표·추락·Lame Mode 및 보상·종료 계약은 동일하다. CPU와 CUDA 제어 경로 모두 물리 후 제어를 적용한다. GPU 옵션은 double 연산 및 FMA 비활성화로 원본 계산 순서를 유지한다. CPU 물리와 GPU 제어 사이 전송 비용도 벤치마크에 포함한다.

## 행동과 관측

행동은 `Discrete(16)`이며 `mask = H*1 + J*2 + K*4 + L*8`이다. 누름·유지·뗌을 이전 마스크와 비교해 원본 Flixel `pressed`, `justPressed`, `justReleased`에 대응시킨다. 키를 매 프레임 새로 누르는 것으로 처리하지 않는다.

- H: 왼쪽 앞다리, K: 오른쪽 앞다리.
- J: 오른쪽 뒷다리, L: 왼쪽 뒷다리.
- 원본 effector 순서는 K/H/J/L이다.
- 전방 키 카운터가 100을 넘고 연속 전방 입력 수가 5를 넘으면 Lame Horse Mode를 켜고 뒷다리 모터를 비활성화하는 원본 분기를 유지한다.

관측은 `float32 (N,358)`이며 정확한 순서/이름은 `envs/clop/state.py`의 `FEATURES`에 있다.

| 묶음 | 차원 | 내용 |
|---|---:|---|
| 신체 30개 | 270 | 몸통 상대 x, 절대 y, 회전각, sin/cos, 선속도, 각속도, arbiter 수 |
| 모터 20개 | 60 | 속도, 최대 힘, 활성 여부 |
| 다리 effector 4개 | 12 | phase, targetPhase, stand timer |
| 게임·과제 상태 | 16 | 전역 x, 원작 점수, 전방 입력 카운터, Lame Mode, 생존/정지/제어 상태, 접촉 수, 비접촉 프레임, 이전 H/J/K/L, 제한 대비 경과 프레임, 원작 시간 |

각 몸통 상대 x는 48, y와 선속도는 480, 회전각은 π, 각속도는 20으로 나눈다. 모터 속도는 100, 힘은 28500으로 나눈다. 특정 채널을 임의로 clamp하지 않는다. 이는 Nape의 모든 warm-start/접촉 캐시를 포함하는 완전한 상태 스냅샷이라는 주장이 아니다.

## 보상·종료·평가

기본 보상은 `(이전 body2.x - 현재 body2.x)/48`이다. 방향이 반대면 음의 보상을 받는다. 별도의 생존·사망·성공 보너스나 QWOP 전용 보상을 추가하지 않았다. 48은 원본의 속도 환산에 쓰는 상수이며 실제 SI 미터로 검증한 값은 아니다. 원작의 게임 점수는 발굽 접촉 위치에 따라 별도로 계산하며 torso 진행량과 구분한다.

- 원본 사망 플래그(`_gameOver`)는 `terminated=True`이다.
- `body2.x < -7600`에서 원본 목표 도착 분기가 실행되면 성공으로 종료한다. 0.5초 뒤 결과 패널을 띄우는 벽시계 지연은 학습하지 않는다.
- 시간 제한은 `truncated=True`이며 원본 사망과 구분하고 마지막 관측에서 bootstrap한다. 기본 제한은 18,000업데이트, 물리 시간 300초이다.
- 배치 환경의 same-step autoreset은 마지막 관측, 누적 보상, 프레임 수, 거리, 원작 점수, 성공 여부를 **초기화 전** 값으로 보존한다.
- 평가는 새 원본 시작 상태에서 greedy policy로 실행하며 거리, 원작 점수, 성공률, 물리 시간과 원작 표시 시간을 각각 기록한다. 단일 deterministic 시작의 결과를 다양한 초기 조건에서의 일반 성공 확률로 해석하지 않는다.

## 사용

```powershell
python -m games.clop.build
python -m games.clop.prepare_direct
python -m unittest tests.test_clop -q
python -m games.clop.validate --output measurements/NEW_CLOP_VALIDATION
python -m games.clop.validate_mechanics --output measurements/NEW_CLOP_MECHANICS.json
python -m games.clop.validate_direct --output measurements/NEW_CLOP_DIRECT_VALIDATION
python -m games.clop.benchmark --output measurements/NEW_CLOP_SPEED
# 네이티브 C++ worker: 빌드, direct와 비트 단위 대조, 처리량
python -m games.clop.prepare_native
python -m games.clop.validate_native --output measurements/NEW_CLOP_NATIVE_PARITY.json
python -m tools.benchmark.clop_native --output measurements/NEW_CLOP_NATIVE_SPEED
python -m flashgame_rl list
python -m flashgame_rl train --game clop --algorithm ppo --env-config configs/games/clop_env.json --num-envs 4 --num-steps 32 --num-minibatches 4 --total-timesteps 128000
python -m flashgame_rl train --game clop --algorithm pqn --env-config configs/games/clop_env.json --num-envs 4 --num-steps 32 --num-minibatches 4 --total-timesteps 128000
# Node direct 실행 비교
python -m flashgame_rl train --game clop --algorithm ppo --env-config configs/games/clop_direct_env.json --num-envs 128 --num-steps 32 --num-minibatches 4 --total-timesteps 128000
python -m flashgame_rl evaluate runs/clop/YOUR_RUN/final.pt
# 시험 옵션: 다리 제어 CUDA, 충돌·관절 물리는 CPU
python -m flashgame_rl train --game clop --algorithm ppo --env-config configs/games/clop_cuda_controls_env.json --num-envs 128 --num-steps 32 --num-minibatches 4 --device cuda --total-timesteps 128000
# 시험 옵션: 전체 물리 CUDA. 현재 CPU보다 느리므로 짧은 연결 검사에 사용한다.
python -m games.clop.prepare_gpu
python -m games.clop.smoke_gpu_training --output runs/clop/NEW_CUDA_SMOKE
```

표준 `mlp`와 기존 PPO/PQN learner·optimizer·체크포인트·TensorBoard를 재사용한다. PQN은 기본 LayerNorm을 유지하며 PPO는 명시적으로 요청했을 때만 켠다. 학습 출력은 `runs/clop/.../`에 저장한다. 학습 시작 때 실제 모델과 설정을 출력한다. 128환경·6worker 등 큰 구성의 처리량은 실제로 측정하고, 환경만의 속도와 PPO 업데이트를 포함한 속도를 구분한다. CUDA 제어 옵션을 피카츄 배구처럼 전체 물리가 GPU에 상주하는 환경으로 해석하면 안 된다.

## 검증 범위

`games.clop.validate`는 원본 FlxGame의 step/update 경로와 동기식 PlayState.update 경로의 모든 358개 float32 관측 및 보상/종료 통계를 비교한다. 16개 고정 키 마스크와 seed123의 무작위 입력 4열, 독립 world, 초기화, inactive freeze, 시간 제한과 마지막 관측을 검사한다. 생성 SWF를 다시 디컴파일해 Nape/PhysicsData/Effector와 주요 원본 업데이트·제어 메서드도 비교한다.

이는 Ruffle에서의 유한 행동열 검증이며 Adobe Flash Player 또는 모든 가능한 상태에 대한 동등성 증명은 아니다. 짧은 학습 연결 시험은 게임 클리어 성능 검증과 구분한다. 실제 검증·학습 시험 기록은 [CLOP 연결 검증](../comparisons/clop_integration_20261029.md)에 정리한다.

`validate_mechanics`는 별도 `mechanics.swf`에서 위치와 입력 카운터를 주입해 목표·추락·Lame Mode 분기를 검사한다. 이 결과는 원래 시작점에서 해당 위치까지 플레이했다는 증거가 아니다. 학습용 `training.swf`에는 이 주입 메서드나 명령을 넣지 않는다.

## 실행 속도 개선 기록

- [CPU rollout 최적화와 QWOP 비교](../comparisons/clop_rollout_opt_20261030.md)
- [Nape 네이티브 실행: 원인 진단·비트 단위 대조·처리량](../comparisons/clop_native_20261030.md)
