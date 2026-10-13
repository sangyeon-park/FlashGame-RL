# QWOP: 원본 엔진 기반 환경과 observation 설계

## 실행

기존 `walk-the-stork`와 `struggling`에 이어 `--game qwop`를 추가했다.
공통 PQN/PPO, optimizer, plasticity, TensorBoard, 평가, 체크포인트 코드를 사용한다.
기본 `chrome` backend는 설치된 Chrome의 V8에서 원본 float64 Box2D를 JIT 실행한다.
desktop 게임 규칙은 `qwop_fast.js`에 분리했으며, 화면/음악 계산을 제거했다.
여러 world의 결과는 float32 관측/float64 지표를 binary batch로 묶어 전달한다.
Chrome 환경은 기본 6개 독립 프로세스에 world를 나눈다. 각 프로세스가 별도 Chrome 엔진을
실행하며 내부 world는 순차 처리한다. 128개 world는 22/22/21/21/21/21개로 분할한다.
`--qwop-worker-mode thread --qwop-workers 2`는 이전 Web Worker 2개 방식이다.
`--qwop-worker-mode thread --qwop-workers 1`은 기존 단일 스레드 방식이다.
`--device cuda`는 정책/학습 텐서만 CUDA로 옮긴다. 물리의 GPU 병렬화는 아니다.
`--qwop-backend node`는 수정된 원본 Main.update/Node/JSON 비교 backend다.
`--qwop-backend embedded`는 기존 MiniRacer/shared-array backend다. Windows에서
Chrome와 삼각함수의 하위 비트가 달라 장기 궤적이 어긋나므로 원본 전이용 기본값으로 사용하지 않는다.

```powershell
python -m RL.train --game qwop --algorithm pqn --total-timesteps 24000000 --num-envs 16 --num-steps 32 --num-minibatches 8 --update-epochs 2 --seed 1 --device cpu
python -m RL.train --game qwop --algorithm ppo --total-timesteps 24000000 --num-envs 16 --num-steps 32 --num-minibatches 8 --update-epochs 2 --seed 1 --device cpu
python -m tensorboard.main --logdir RL/results/qwop --port 6006
python -m RL.evaluate_checkpoint <checkpoint.pt> --output <evaluation.json>
```

이 컴퓨터의 hidden 512/4096 rollout 배치에서는 CPU + 6개 프로세스가 최신 비교에서
가장 빨랐다. 다음 실행에서는 `--device cpu --qwop-worker-mode process --qwop-workers 6`을 권장한다.
`--device auto`의 기존 CUDA 선택 규칙은 유지하며, worker는 물리만 CPU에서 병렬 처리한다.

새 checkout에는 아래 명령으로 원본 파일을 먼저 받는다.
Node.js는 `--qwop-backend node` 비교 구현과 Node runtime test에만 필요하다.
현재 작업 환경에는 다운로드한 파일이 있다. 두 파일은 `.gitignore`에 포함되어 있다.

```powershell
python -m pip install -r RL/requirements.txt
python -m RL.fetch_qwop
```

기본 학습/평가 제한은 7,500 프레임, 평가는 결정적 원래 시작점에서 greedy 1회다.
원본 엔진의 동작에는 물리적 난수가 없으며, random-policy 평가의 seed는 행동 RNG다.
동일한 greedy 정책으로 같은 시작점을 여러 번 평가하면 같은 결과가 반복된다.
기본 random baseline은 독립 seed=10001로 100회다.
환경 설정을 바꾸려면 `qwop_env.json`을 복사해 `--env-config <파일>`로 지정한다.
2026-10-05 최초 3천만 step 학습은 약 127만 step에서 worker 종료로 실패했다.
후속 검사에서 이전 adapter의 atlas 파싱 오류도 발견했다. JSON을 원본 실행 영역에서
파싱하지 않아 배열을 hash로 잘못 판정하고 numeric index를 문자열 순서로 정렬했으며,
신체의 크기·질량이 바뀌었다. 이 이전 run은 실제 QWOP 성능 근거로 사용하면 안 된다.
수정 이후 Node/embedded 모두 원본 브라우저의 신체 크기·질량·전이와 대조했다.

## 확보한 코드와 근거

1. 2026-10-05 제작자 사이트의 실행 코드
   [QWOP.min.js](https://www.foddy.net/QWOP.min.js)를 직접 내려받았다.
   Haxe에서 JavaScript로 컴파일된 `Main`, `Box`, `ContactListener`, Box2D가 포함된다.
   편집 가능한 원래 Haxe 프로젝트를 확보한 것은 아니다.
2. [qwop-gym](https://github.com/smanolloff/qwop-gym)의
   commit `01bcd0465da89796b15b5d007ad7df5bd835ff17`에서 참고 코드와
   `assetbundle.parcel`을 확보했다. 제작자 사이트 `/assets/assetbundle.parcel`은
   이번 조사에서 404였으므로 이 고정 버전의 보존 자산을 사용했다.
3. 자산의 압축을 해제하고 Haxe serialization을 원본 `haxe.Unserializer`로 읽었다.
   `playercolor.json`과 `UISprites.json`의 sprite 크기, PNG 헤더의 지형 이미지 크기를
   원본처럼 충돌 상자 크기로 사용한다. 임의의 stick-figure 재구현이 아니다.
4. `create_world`, `create_player`, `create_hurdle`, `beginContact`, `endContact`,
   `endGame`과 Box2D 메서드는 그대로 실행한다. Node 비교 backend의 `Main.update`도 원본이다.
   embedded backend는 위의 프레임 순서에서 desktop 물리·게임 규칙만 분리한다.
   음악/키 sprite/shader 갱신을 생략하고 pose/관절/접촉/게임 상태는 유지한다.
   Box2D를 다른 C++ 버전으로 포팅한 구현은 아니다. Python 내부의 V8 native library가
   원본 solver를 JIT 실행한다. 아래의 유한 비교 범위에서 브라우저 전이를 확인했다.

| 파일 | 크기 | SHA-256 |
|---|---:|---|
| QWOP.min.js | 565,606 bytes | `da9b65116d3a2ce36e8a6617ae2c9d16da8519b9ed38ae3d4ff31d7cef5b1e21` |
| assetbundle.parcel | 197,834 bytes | `3bee77a8d76ddc08225910d343578af3f2974e407e1faacbf3528733a7db0a83` |

원본 게임은 공개 다운로드 가능하지만 오픈소스 프로젝트로 취급하지 않는다.
[참고 프로젝트의 설명](https://github.com/smanolloff/qwop-gym/blob/01bcd0465da89796b15b5d007ad7df5bd835ff17/doc/game.md)에
따라 원본 파일을 저장소에 재배포하지 않고 로컬 다운로드와 해시를 기록한다.
참고 코드의 Apache-2.0 license는 `measurements/qwop_analysis/LICENSE`에 보존했다.
우리 환경은 qwop-gym의 브라우저/WebSocket protocol을 사용하지 않는다.

## MDP 정의와 관측의 범위

정확한 simulator MDP를 다음과 같이 정의한다.

\[
\mathcal M=(S,A,T,R,\rho_0,\gamma).
\]

- **S**: 원본 world의 전체 상태. 신체 12개, hurdle 2개, 바닥 3개와 시작 블록의
  rigid-body 상태, 12개 관절, fixture/broadphase/contact/solver cache,
  sleep flag와 sleep time, sweep, 힘/토크, world의 이전 dt와 body/joint/contact 순서,
  게임/카메라/입력/진행 상태, 에피소드 프레임 수를 포함한다.
- **A**: `Discrete(16)`, 4개 키의 누름 상태를 정하는 bitmask.
- **T**: 입력 설정 후 `Main.update(1/30)` 한 번. 내부 실제 물리 전이는
  `world.step(0.04, 5, 5)`다. 5는 velocity/position solver iteration 수다.
- **rho0**: 원본의 신체 좌표·각도·관절·지형에서 시작하는 새 world.
  임의 pose, curriculum, 전문가 행동, random start는 없다.
- **R**: 아래 진행 보상과 종료 보상.
- **gamma**: 기존 PQN/PPO 기본값 0.99. 매 **프레임**에 적용한다.

**학습 입력 `o = phi(S)`는 아래 288차원이다.** 신체 속도와 관절의 지속 상태를
포함하는 compact internal-state observation이며, 이미지 관측이 아니다.
하지만 contact manifold의 개별 impulse, broadphase 순서, sleep/sweep 상태까지
모두 담은 encoding은 아니다. 따라서 simulator 자체의 MDP와 이 observation을
구분해야 한다. **288차원만으로 엄밀한 Markov성을 보장하지 않는다.** 관측만을
상태로 간주하면 엔진 수치 캐시가 숨겨진 POMDP다. PPO/PQN MLP는 이 compact
관측으로 학습할 수 있으며, Markov observation의 동등성 증명까지 완료한 것은 아니다.
Strict Markov 관측이 필요하면 위의 추가 엔진 상태를 고정 순서로 encode하거나
full engine snapshot을 입력으로 사용해야 한다. frame stack만으로 보장이 생기지는 않는다.

## 행동: 16가지 키 조합

`a = Q + 2W + 4O + 8P`, 각 키 상태는 0/1이다. 무입력도 포함한다.

| 행동 | 키 | 행동 | 키 |
|---:|---|---:|---|
| 0 | 없음 | 8 | P |
| 1 | Q | 9 | QP |
| 2 | W | 10 | WP |
| 3 | QW | 11 | QWP |
| 4 | O | 12 | OP |
| 5 | QO | 13 | QOP |
| 6 | WO | 14 | WOP |
| 7 | QWO | 15 | QWOP |

각 프레임에 `oninputdown/up`으로 4개 키의 현재 상태를 지정한다. 이 메서드는
boolean 대입만 하므로 held key를 유지해도 반복 입력 이벤트의 추가 물리 효과는 없다.

원본 우선순위를 그대로 둔다. Q와 W를 함께 누르면 **Q**, O와 P를 함께 누르면 **O**.
일부 키 조합은 동일한 전이지만 행동을 mask하거나 삭제하지 않았다.

| 입력 | 오른쪽 hip | 왼쪽 hip | 오른쪽 knee | 왼쪽 knee |
|---|---:|---:|---:|---:|
| Q | +2.5 | -2.5 | O/P에 따름 | O/P에 따름 |
| W | -2.5 | +2.5 | O/P에 따름 | O/P에 따름 |
| O | Q/W에 따름 | Q/W에 따름 | +2.5 | -2.5 |
| P | Q/W에 따름 | Q/W에 따름 | -2.5 | +2.5 |

모터 속도 단위는 rad/s다. Q/W는 shoulder 모터에 ±2, elbow motorSpeed에 ±10도
설정한다. elbow의 원래 motor enabled/torque 설정도 유지하므로 이를 그대로
활성 토크가 적용된다고 해석하면 안 된다.

O는 왼쪽 hip 제한을 [-1,1], 오른쪽을 [-1.3,0.7]로 바꾼다.
P는 왼쪽 [-1.5,0.5], 오른쪽 [-0.8,1.2]로 바꾼다. **키를 떼면 이 제한이 원복되지 않는다.**
따라서 pose/velocity만 관측하거나 마지막 key만 넣으면 이 중요한 상태를 잃는다.
실제 lower/upperAngle을 직접 관측한다.

## 프레임 업데이트 순서와 단위

원본 `Main.update`의 순서는 다음과 같다.

1. pause/gameEnded 조건에 따라 `scoreTime += 1/30`.
2. accelerometer 조건. 이 환경은 desktop keyboard 모드이며 두 vector를 0으로 둔다.
3. **이전 카메라 x**에 따라 실제 물리 바닥 타일 3개를 재배치.
4. head에 `-4*(head_angle+0.2)` 토크, 음악용 속도 기록.
5. Q/W 모터 설정, O/P 무릎 모터와 지속 hip 제한 설정, 키 UI 갱신.
6. firstClick=true, pause=false이면 `Box2D.step(0.04,5,5)`.
   접촉 callback은 이 안에서 fallen/jumped/jumpLanded와 landing score를 바꾼다.
7. 카메라 갱신, `jumpLanded=false`이면 torso world center에서 표시 score 갱신.
8. shader 계산, jumpLanded/fallen 조건에 따라 `endGame`.
9. adapter가 reward와 최종 observation을 읽고, done인 world만 새로 생성.

물리 좌표 10 = 표시 거리 1m, worldScale=20px/물리좌표이므로 200px=1m다.
중력은 원본 `gravity=10`이며 y가 아래로 증가한다.
**물리 dt=0.04초, Main의 시간 인자=1/30초, 종료 UI의 `scoreTime/10`은 서로 다르다.**
7,500프레임은 물리 적분 시간 300초다. 브라우저의 벽시계 프레임 간격을 사용하지 않는다.
장애물은 `hurdleAt=10000px`, 즉 50m; 모래 착지 구간 시작은 `sandPitAt=20000px`, 즉 100m다.
torso는 x≈0.251117m에서 생성된다. 임의로 x=0에 재배치하지 않았다.

## Observation: 288 float32

계산은 JavaScript Number(float64), 신경망 입력은 float32다.
고정 물리 스케일을 쓰며 clip하거나 running statistics로 정규화하지 않는다.
raw angle도 넣어 head의 `angle+0.2` 토크에서 winding 정보가 사라지지 않도록 했다.

| 인덱스 (0부터) | 개수 | 내용 |
|---|---:|---|
| 0–111 | 112 | 14 body × 8 |
| 112–243 | 132 | 12 joint × 11 |
| 244–257 | 14 | 각 body의 track 접촉 bit |
| 258–271 | 14 | 각 body의 hurdle 접촉 bit |
| 272 | 1 | camera x / 20000 |
| 273–275 | 3 | 실제 floor tile x / 1000 |
| 276–279 | 4 | QDown, WDown, ODown, PDown |
| 280–284 | 5 | jumped, jumpLanded, fallen, gameEnded, started |
| 285 | 1 | 원본 score / 100 |
| 286 | 1 | scoreTime / 3000 |
| 287 | 1 | frame / episode limit (limit=None이면 7500) |

body 순서는 다음과 같다.

```text
torso, head, leftArm, leftCalf, leftFoot, leftForearm, leftThigh,
rightArm, rightCalf, rightFoot, rightForearm, rightThigh, hurdleBase, hurdleTop
```

각 body의 8개 값:

```text
x_feature, y/10, angle/pi, sin(angle), cos(angle), vx/20, vy/20, angular_velocity/10
```

torso x_feature는 절대 `x/1000`; 나머지는 `(x-torso_x)/10`이다.
몸과 장애물의 상대 거리뿐 아니라 전체 코스상의 위치도 보존한다.
ground/hurdle bit는 broadphase overlap이 아니라 원본 contact의 `isTouching()`이다.

joint 순서는 다음과 같다.

```text
neck, leftShoulder, leftElbow, leftHip, leftKnee, leftAnkle,
rightShoulder, rightElbow, rightHip, rightKnee, rightAnkle, hurdleJoint
```

각 joint의 11개 값:

```text
joint_angle/pi, (bodyB_angular_velocity-bodyA_angular_velocity)/10,
motorSpeed/10, lowerAngle/pi, upperAngle/pi, enableMotor, enableLimit,
pivotForce.x/100, pivotForce.y/100, motorForce/100, limitForce/100
```

이 원본 Box2D 버전은 revolute joint cache에 `m_pivotForce`, `m_motorForce`,
`m_limitForce`를 사용한다. 최신 Box2D API의 `m_impulse`를 가정하지 않았다.
힘 cache는 수치 상태 보존에 도움이 되지만 모든 contact cache를 대체하지는 않는다.
게임 `highScore`와 음악 `speedArray`는 물리/보상에 영향이 없어서 학습 관측에서 제외했다.

## 보상과 종료

2026-10-11 진행 보상 재실험 완료 후 사용자 요청으로
기본 파일 `qwop_env.json`과 `qwop_completion_time_env.json`을 유한 완주 시간 모드로 변경했다.
진행도 potential_scale=1, gamma=1, final epsilon=0.1로 처음부터 PQN을 학습한다.
이전 무제한 진행 보상은 과거 체크포인트 설정에 보존되어 있다.
2026-10-09의 PPO gamma=1 및 potential_scale=0.1 실험과 구별한다.
기존 체크포인트에는 새 모드를 소급 적용하지 않는다.

유한 과제의 기한은 H=7,500 물리 프레임(명목 게임 시간 250초)이다.
매 프레임 기본 보상은 −1/H이고, 정상 착지 종료에는 +1,
실패 종료에는 −(H−n)/H를 추가한다. n은 실패 프레임이다.
시간 제한도 과제 실패이며 같은 남은 비용을 적용한다.
따라서 기본 에피소드 수익은 정상 완주 시 **1−착지시간/250초**,
실패/시간 제한 시 **−1**이다. 일찍 넘어져 시간 비용을 회피할 수 없다.

새 기본 보상에는 Phi(s)=clip(torso_distance_m/100,0,1)의 차이를 보조 보상으로 더한다.
100m를 넘은 추가 진행과 자세에는 보상을 주지 않는다. 과거 PPO 실험은 scale=0.1이었다.
모든 종료 상태(성공, 추락, 시간 제한)의 Phi는 0으로 설정한다.
gamma=1에서 합계는 −Phi(초기 상태)라는 정책 독립 상수만 남는다.
특정 자세나 종료 거리는 최종 수익의 우열을 바꾸지 않는다.
2026-10-11 gamma=1 PQN 실행은 완주 없이 Q 평균이 163까지 상승해 중단했다.
선택 옵션 `--qwop-completion-q-bounds`는 이 모드(scale=1, horizon=episode limit)에서만
Q 출력을 `-(1-t/H)-Phi(s)`와 `1-Phi(s)` 사이로 제한한다. sigmoid 출력과 final bias=-4를
사용하며 기존 unbounded 체크포인트/다른 게임은 변경하지 않는다. 이는 수익 범위를 벗어나는
추정을 막는 구조적 제약이지, 완주 발견 또는 최적 정책 학습의 보장은 아니다.

### PQN 보상 커리큘럼

2026-10-11 사용자 수정 이후 기본 `qwop_env.json`은 `completion_distance`다.
정상 native 점프 착지의 총보상은 `clip((250-T_seconds)/200,0,1)`이며
50초 이하 1, 150초 .5, 250초 0이다. 추락 및 7500프레임 timeout의 총보상은
`-1+clip(final_torso_distance_m/100,0,1)`이다. 음수 거리와 100m 초과도 clipping한다.
이 범위는 에피소드 전체 할인 없는 총보상이며, 개별 프레임 reward나 Q출력 범위가 아니다.
2026-10-12 수정: 모든 프레임에서 `Phi(next)-Phi(prev)`의 부호 있는 진행 보상을 준다.
매 프레임 시간비용은 제거한다. 종료 프레임에는 실패/timeout이면 `-1+Phi(initial)`,
정상 착지면 `target-Phi(final)+Phi(initial)`을 추가한다. 따라서 전체 할인 없는 합은
위 목표 총보상과 정확히 일치하며 실패 시 시간비용을 환급하는 항이 없다.
속도는 정상 착지 목표에만 반영한다. 종료 전에는 미래의 성공 여부를 알 수 없으므로
결과 보정은 종료 시 남는다. 과거 시간비용 버전은 각 실험의 frozen source에 보존한다.
gamma=.999 및 .99를 비교하며 timeout bootstrap=0, 기본 선형 Q출력과 PyTorch 기본 초기화를 사용한다.
gamma<1인 학습 할인 수익은 이 할인 없는 총보상 공식과 다르며 목적 보존 shaping은 아니다.
관측은 원래 288차원이며 alpha 조건이나 커리큘럼 gate는 이 새 기본 목적에 사용하지 않는다.
원본 물리, native 성공 판정과 키 행동은 유지한다. 100m에서 실패와 250초 정상 착지는
둘 다 0이라는 동점이 있고, 이는 사용자 지정 수식의 결과다.

아래는 중단된 이전 커리큘럼의 정의이며 기존 checkpoint 재평가용으로 보존한다.

`qwop_curriculum_env.json`은 처음부터 시작하는 PQN gamma=1 실험이다.
초기 보상은 `delta clip(distance,0,100) - .01/frame`, 정상 착지 +20,
실패/시간초과 -5다. 최종 보상은 위 유한 완주 시간 보상(scale=1)의 100배다.
`r=(1-alpha)*초기보상+alpha*최종보상`이며 alpha는 에피소드 시작 때 고정한다.
원래 288차원 관측 뒤에 에피소드 alpha를 추가해 289차원으로 학습한다.
원본 물리와 성공 판정은 바꾸지 않는다. gamma=1과 시간초과 bootstrap=0을 유지한다.

최근100훈련 에피소드에서 정상 착지40회 이상, 현재 단계의 greedy 평가2회 연속 정상
착지를 모두 만족하면 alpha를 5M 물리프레임에 걸쳐 0에서1로 높인다. 조건이 무너지면
증가를 멈추고, 이전 단계로 되돌리지 않는다. 조건을 끝내 못 채우면 최종 단계에 도달하지
못한 것으로 보고한다. 이는 heuristic이며 일반적 성공률이나 수렴 보장이 아니다.
`curriculum/mix`, 단계 평가, 최종 목적 평가, 개별 환경의 alpha범위를 기록한다.
best.pt는 항상 alpha=1의 원본 시작 greedy 정상 착지 평가로만 선정한다.
`stage_latest_clean.pt`는 해당 보상 단계에서만 확인한 모델이며 최종 목적 best와 구별한다.

Q 출력은 관측 alpha에서 해당 에피소드의 남은 수익 범위에 sigmoid로 제한한다.
초기 단계 범위는 `-100*Phi-75*remaining-5 .. 100*(1-Phi)+20`, 최종 단계는
`100*(-remaining-Phi) .. 100*(1-Phi)`이고 혼합 단계는 두 범위의 가중합이다.
시간 remaining=1-frame/7500이며 output weight gain=.01, bias=-.405465로 새 초기화한다.
`death_reward`, `qwop_time_penalty`, `qwop_success_reward`, `qwop_progress_cap`은
completion_time 모드에서는 사용하지 않는다.

환경의 native terminated/truncated 플래그는 보존하지만, 학습 버퍼에 기록할 때는
둘 중 어느 하나라도 켜지면 terminal로 처리하여 시간 제한 bootstrap을 0으로 만든다.
사전 학습 검증과 실제 trainer 모두 같은 `learning_terminated` 함수를 사용한다.
potential_scale=0이면 gamma<1도 허용한다. 위 수익 공식은 할인하지 않은
episode_return이며, gamma=0.999로 학습하는 할인 수익과 완전히 같지는 않다.
과거 potential shaping(scale>0)은 gamma=1에서만 허용하며,
completion_time의 할인된 action repeat는 여전히 거부한다.
GAE lambda와 PPO clipping/entropy는 추정 및 최적화 설정이며,
정렬된 에피소드 수익이 최적 정책의 발견을 보장하지는 않는다.

아래는 이전 `progress` 모드의 보상 및 시간 제한 처리이다.

torso 위치 `d_t = torso_x/10` (m)를 사용한다.

\[
r_t=(\min(d_{t+1},100)-\min(d_t,100))-0.03
  +50\mathbf1[\text{clean landing termination}]
  +\text{death_reward}\mathbf1[\text{native failed termination}].
\]

2026-10-09 속도 보상 실험의 기본 death_reward=-20.0이다. 진행 보상은 반올림한 UI score의 차이가 아니다.
`qwop_time_penalty`, `qwop_success_reward`, `qwop_progress_cap`으로 각각 시간 비용,
정상 착지 보너스, 진행 보상의 거리 상한을 저장한다. 100m 뒤에는 시간 비용과 종료 보상만 남고,
100m 아래로 후퇴하면 음의 진행 보상을 유지한다. 물리 거리와 score 자체는 상한으로 자르지 않는다.
이 필드가 없는 과거 체크포인트는 이전 보상(무제한 거리 차이 −0.01, 정상 착지 +20)을
그대로 사용하며 당시의 death_reward도 유지한다. reward helper는 모든 backend가 공유한다.
시간 비용은 제자리에서 멈춘 정책을 줄이고, 자세·무릎 각도에 특정 동작 보너스는 주지 않는다.
공통 EnvConfig의 `alive_reward`, `observation_mode`는 QWOP에서는 사용하지 않는다.
QWOP의 `physics_dtype`는 원본 Number에 맞춰 float64만 허용한다.

- **terminated**: 원본 `gameEnded=true`. 학습의 성공은 `gameEnded && jumpLanded && !fallen`이다.
  원본은 접촉점이 모래 구간에 진입하면 jumped를 설정하고, 이후 착지에서 jumpLanded를 설정한다.
  jumped 이후 팔/머리 접촉도 jumpLanded를 설정할 수 있다는 원래 규칙을 유지한다.
  표시 거리만으로 성공을 만들어내지 않는다.
- **실패**: 종료했지만 정상 착지 조건을 만족하지 못한 경우. jumped 이후 팔/머리 접촉으로
  jumpLanded와 fallen이 함께 켜진 경우에도 실패 보상을 적용한다.

`finish_time_seconds`는 정상 착지 종료 프레임/30이다. `best.pt`는 평가의 모든
에피소드가 정상 착지로 끝난 경우에만 저장하며, 평균 착지 종료 시간이 더 짧을 때
갱신한다. 실패/시간 제한 종료는 후보에서 제외하고 동률에서는 기존 모델을 유지한다.
정상 완주 평가가 아직 없다면 `best.pt`를 만들지 않으며 latest/final은 계속 저장한다.
기존 거리 기준 체크포인트는 이 새 선정 기준의 기록으로 간주하지 않는다.
- **truncated**: native 종료 없이 max_episode_steps에 도달.
  시간 제한은 실패 보상이나 성공 보너스를 주지 않는다.
- **autoreset**: 종료 world만 새로 생성하고 `obs`는 reset 이후 값이다.
  embedded backend의 `final_obs`는 실제 truncation이 있는 batch에만 Python에 반환한다.
  해당 환경의 reset 이전 관측으로 PQN/PPO bootstrap을 계산하며, native 종료는 bootstrap하지 않는다.
- **reset**: 원본 soft `Main.reset()` 대신 world를 재생성한다. 이전 contact/solver/static
  history를 에피소드에 넘기지 않는다. 처음 생성한 pose에서 최초 행동부터 진행한다.

끝점 너머/뒤로 멀리 이동한 경우 임의의 ±거리 컷을 추가하지 않는다. 따라서 native endGame에
진입하지 않는 정책은 시간 제한으로 끝난다. `eval_max_steps=None`도 평가에서는 7500으로
제한해 baseline/평가가 무기한 걸리지 않게 한다. 실제 적용 제한은 이 문서와 평가에 기록된다.

## 로그와 모델 선택

`RL/results/qwop/{algorithm}_{timestamp}`에 저장한다.
훈련 전에 실제 instantiated model diagram, resolved hyperparameters를 출력하고 저장한다.
PQN은 LayerNorm 유지, PPO는 기존처럼 기본 LayerNorm 없음이다.

- `train/episode_return`, `train/score`: 완료한 개별 에피소드의 보상과 원본 표시 score.
- `train/recent_clear_rate`, `eval/clear_rate`: 넘어지지 않고 착지한 성공 종료 비율.
- `eval/score`: 원본 표시 거리 점수(m). QWOP은 중복 거리 그래프인 `eval/q`를 기록하지 않는다.
- `eval/frames`: 평균 에피소드 프레임.
- JSON의 `distance_m`: 반올림되지 않은 torso 위치; `score`: 원래 표시 점수.
- `eval/finish_time_seconds`: 정상 착지로 종료한 에피소드의 평균 프레임/30.
- best checkpoint: **평가 전체 정상 완주 → 평균 착지 종료 시간 최소화**.
  100m 도달 시간이나 착지 거리로 모델을 선정하지 않는다.
- config/checkpoint에 Python과 engine adapter, 원본 두 파일의 해시를 기록한다.
- 공통 resume는 모델/optimizer/스케줄만 복원하고 환경/RNG는 재시작한다.

## 검증과 남은 범위

```powershell
node RL/test_qwop_engine.cjs
python -m unittest discover -s RL -t . -q
```

Node runtime tests는 물리 dt, 키 우선순위, 지속 hip 제한, 직접 원본 메서드를 호출한
trajectory와 batch wrapper의 동일성, 독립 world, fresh reset, 진행 reward, truncation의
final_obs, native failure/autoreset과 atlas geometry regression을 확인한다.
수정된 물리에서 O만 유지한 경우 native 실패는 48프레임이다.
Python tests는 실제 Node 연결, observation shape/finite, 최종 관측과 autoreset,
seeded random evaluation과 budget, 잘못된 행동 검사를 확인한다.
기존 두 게임의 환경/CLI/TensorBoard 및 공통 PQN/PPO를 포함해 85개 테스트가 통과했다.

각 알고리즘의 128스텝 연결 검증 artifact는
`measurements/qwop_analysis/pqn_smoke`와 `ppo_smoke`다.
이는 실행/업데이트/평가/로그/체크포인트 연결 검증이며 QWOP를 완주하도록 학습했다는 결과가 아니다.
추가 검증 artifact는 `measurements/qwop_timing_20261005/REPORT.md`에 정리했다.
실제 Chrome의 원본 초기화·Sprite·Box2D·Main.update를 유지하고 자동 업데이트만 멈춰,
8개 시나리오를 frame 단위로 embedded backend와 비교했다. 원래 시작점에서 무입력,
O 유지, 모든 키 조합, 지속 hip 제한, 저장 best/interrupted 정책을 확인했다.
장애물과 성공 착지는 해당 위치에 신체 상태를 주입한 검사다. 원래 시작점부터의 완주가 아니다.
비교한 915 frame에서 float32 관측 최대 오차 약 1.6e-14, 보상 오차 0, 종료/성공 판정이 일치했다.
이는 유한 궤적 검사이며 모든 도달 가능한 상태의 동등성 증명은 아니다.
compact 관측의 strict Markov 검증과 장기 학습 성능도 별도 과제다.

2026-10-08 best checkpoint(11,878,400 step)를 원래 시작점부터 실제 Chrome에 적용한
장기 검사에서는 embedded의 120.31m 성공이 재현되지 않았다. 원본의 자동 30Hz 루프에서
매 프레임 추론한 실행은 189.55초에 100m를 넘었지만, 약 110.75m에서 마지막 신체 지면 접촉을
잃고 트랙 아래로 떨어졌다. 256.08초, torso 117.41m까지 결과 화면과 성공 판정은 없었다.
별도의 PyTorch 직접 추론/수동 frame 실행에서도 완주가 재현되지 않았다.
같은 행동을 두 backend에 적용하면 초기의 미세한 solver 상태 차이가 장기적으로 증폭된다.
따라서 위의 915 frame 검사를 장기 정책 전이의 동등성 근거로 사용하면 안 된다.
당시에는 정확한 차이 원인을 분리하지 못했다. 재현 도구는 `RL/audit_qwop_best_browser.py`,
영상·접촉 로그·보고서는 `D:/RL-training-results/qwop/best_native_audit_20261008/REPORT.md`에 있다.

후속 원인 추적에서 두 차이를 찾았다. 같은 입력의 4번째 물리 frame부터 같은 각도의
`Math.sin`/`Math.cos` 결과가 Chrome와 MiniRacer 사이에서 달랐다. 또한 렌더링 제거 시
`luxe.Camera.set_pos_from_transform`의 bounds 제한을 누락했다. 카메라 x의 상한 20,933px에서
원본의 바닥 재배치는 멈추지만 기존 backend에서는 계속 이동하여 끝부분의 지면이 달랐다.
원본 카메라의 좌표 listener와 bounds 공식을 `PhysicsCamera`로 복원하고,
Chrome runtime의 무수정 Math를 쓰는 `qwop_chrome.py`를 기본 학습 backend로 추가했다.
Node 비교 backend에도 동일한 카메라 수정이 적용된다. 원본 게임의 Math나 solver는 변경하지 않는다.
기존 checkpoint의 backend 설정은 보존되어 있으므로 수정된 환경에서 평가하려면
`python -m RL.evaluate_checkpoint <checkpoint.pt> --qwop-backend chrome`을 사용한다.
기존 embedded run을 같은 실험으로 이어 붙이지 않는다. 모델 가중치는 별도로 평가할 수 있지만
물리 전이가 달라진 새 학습은 별도 run으로 기록해야 한다.

수정 후 원본 Chrome와 같은 행동을 적용한 6개 시나리오, 총 8,069 frame에서
float64 관측 오차가 0이었다. 218개 시점에서 비교한 신체/관절/접촉 manifold의
673,677개 수치·불리언 cache 값도 같았다. best 정책의 7,500 frame는 원래 시작점부터
100m 이후 추락까지 포함한다. 성공 착지는 goal 근처에 상태를 주입한 별도 6 frame 검사이며
원래 시작점부터의 완주가 아니다. 이는 검사한 궤적의 일치이고 모든 상태의 동등성 증명은 아니다.
수정된 환경의 기존 best 재평가는 원본의 PyTorch 제어 검사와 같은 117.62m/미완주였다.
float64 차분 재현 도구는 `measurements/qwop_fidelity_20261008/validate.py`,
근거는 `D:/RL-training-results/qwop/fidelity_20261008/`에 보존했다.

## 2026-10-09 Chrome worker 병렬화

`qwop_worker.js`는 원본 엔진과 같은 render-free adapter를 worker별로 초기화한다.
`qwop_worker_pool.js`는 환경 index를 연속 구간으로 분할하고, 모든 shard의 응답을 받은 뒤
원래 index 순서대로 관측/보상/종료 정보를 합친다. 따라서 on-policy rollout의 동기 경계,
시간 제한 종료의 final observation 및 autoreset 규칙은 유지된다. Worker 내부 결과는
ArrayBuffer를 transfer하며, Chrome-Python 경계의 기존 binary/base64 전송은 유지한다.
브라우저는 한 개이며, Python/Chrome 프로세스를 환경 수만큼 생성하지 않는다.

Blob worker의 location.host는 비어 있으므로 window.location.host에는 실제 localhost
origin의 host를 제공한다. 물리 함수나 Math 함수는 바꾸지 않는다. 기본 `EnvConfig`의
worker 수는 1이라 기존 checkpoint의 누락 필드도 단일 스레드로 복원된다.
초기 병렬화에서는 `qwop_env.json`에 기본값 2를 지정했다. 아래 프로세스 비교 후 기본값은
process/6으로 바뀌었다. 평가 환경 수가 1이면 실제 worker
수도 1로 줄인다. 기존 모델/optimizer 파일은 변경하지 않았다.

128개 world에서 순차 환경과 2/4 worker를 각각 비교했다. 각 비교는 400 frame의
random action/시간 제한 종료와 2,863 frame의 PPO best 정상 착지를 포함한다.
모든 float32 관측과 float64 지표가 정확히 같았으며, 100m는 frame 2,842,
정상 착지는 frame 2,863이었다. 별도 테스트는 불균등 shard, 추락 autoreset,
혼합 종료, final observation, worker 예외 전달과 tensor 소유권도 확인한다.
이는 검사한 궤적의 유한 검증이며 모든 상태의 동등성 증명은 아니다.

같은 hidden 512, 128 x 32 rollout, 32 minibatch x 2 epoch 설정으로 3회 warmup 후
5회 짧은 루프를 측정했다. 평가/plasticity/logging/메모리 감독 비용은 제외했다.

| 장치/worker | 짧은 전체 루프 step/s |
|---|---:|
| CPU/1 | 3,270 |
| CPU/2 | 3,608 |
| CPU/4 | 3,425 |
| CPU/6 | 3,347 |
| GTX 1660 SUPER/4 | 2,826 |

고정 random action trace의 환경 실행만 비교하면 1 worker 3,896 step/s,
4 worker 7,012 step/s였다. 병렬 물리의 이득은 있지만 CPU 신경망 업데이트와
Chrome-Python 전송 비용이 남아 전체 이득은 더 작다. GPU는 현재 설정에서 느렸으므로
기본 장치 선택 규칙이나 optimizer/hyperparameter를 성능 측정만으로 바꾸지 않았다.
브라우저/Node private memory 샘플은 전체 루프에서 1 worker 약 417MB,
2 worker 약 467MB, 4 worker 약 508MB였다. 전체 PC 메모리나 장기 peak 값은 아니다.

재현 도구와 결과는 `measurements/qwop_runtime_diagnosis_20261009/`의
`audit_workers.py`, `worker_parity.json`, `worker_parity_2.json`,
`benchmark_workers.py`, `worker_benchmark.json`에 있다. 측정 중 업데이트는 메모리에서만
실행했으며 추가 학습 run이나 checkpoint를 저장하지 않았다.

## 2026-10-09 독립 프로세스 비교

`qwop_multiprocess.py`는 OS의 독립 Python 프로세스를 생성하고, 각 프로세스가 별도
Chrome의 원본 물리 엔진을 소유한다. 이는 Web Worker 스레드 분할과 구별되는 프로세스
병렬 처리다. 부모는 명령을 모두 보낸 후 모든 응답을 기다린다. world의 상태와 index,
행동/보상/관측 순서는 유지된다. `qwop_process_runner.py`는 PyTorch를 불러오지 않는
물리 전용 진입점이다. 신경망 계산은 부모 프로세스에만 있다.

128개 world의 400 frame random action/시간 제한 종료, 250 frame 혼합 추락/autoreset,
최고 PPO의 2,863 frame 정상 착지까지 단일 Chrome과 프로세스 6개를 비교했다. 모든
StepBatch 필드와 float64 지표가 정확히 같았다. 100m는 frame 2,842(94.7333초),
정상 착지는 frame 2,863(95.4333초)로 동일하다. 시간은 프레임/30Hz 명목 게임 시간이다.
검사한 궤적의 유한 검증이며 모든 물리 상태의 동등성 증명은 아니다.
근거는 `audit_processes.py`와 `process_parity_6.json`이며, 불균등 분할/오류 전달/종료 정리/
tensor 소유권은 `RL/test_qwop_multiprocess.py`에서도 확인한다.

행동, float32 관측, float64 지표, 시간 제한 종료의 final observation은 공유 메모리의
분리된 index 구간으로 교환한다. 파이프는 작은 명령과 완료 응답만 전달한다. 각 Chrome와
자식 Python 경계에는 기존 binary/base64 전송이 남지만, 이를 프로세스별로 동시에 수행한다.
원본 Math/Box2D, 보상, 신경망과 optimizer의 설정은 바꾸지 않았다. 종료 시 자식이 자신의
Chrome을 닫으며, 오류는 부모로 전달되고 전체 pool을 정리한다.

최종 비교는 최신 PPO의 같은 초기 가중치와 설정(hidden 512, CPU 1 thread,
128 x 32 rollout, 32 minibatch x 2 epoch)을 사용했다. 각 variant마다 물리 240 frame와
학습 루프 6회로 준비한 뒤 10회 측정했고, 순서를 뒤집어 2회차를 실행했다. 전체 루프의
처리량은 20회 batch 시간 중앙값, 환경 처리량은 같은 고정 행동 trace의 측정 구간 합계다.
평가/plasticity/logging/메모리 감독 비용은 포함하지 않으며 장기 학습 시간 측정은 아니다.

| 방식/개수 | 짧은 학습 루프 step/s | 환경만 step/s | 프로세스 트리 private 메모리 GiB |
|---|---:|---:|---:|
| 단일 스레드/1 | 3,443 | 6,093 | 1.24 |
| Web Worker/2 | 3,556 | 7,362 | 1.36 |
| Web Worker/4 | 3,692 | 8,238 | 1.40 |
| 독립 프로세스/2 | 3,957 | 11,539 | 1.67 |
| 독립 프로세스/4 | 4,113 | 16,480 | 2.52 |
| 독립 프로세스/6 | 4,251 | 18,827 | 3.22 |

기존 기본값인 Web Worker 2개 대비 프로세스 6개는 짧은 학습 루프 처리량이 약 19.5%,
환경 처리량이 약 2.56배 높았다. 물리/전송 시간을 줄여도 CPU 신경망 업데이트가 남아서
전체 개선은 더 작다. 메모리는 부모 Python과 모든 자식 Python/Chrome/Node를 포함한
private commit 샘플의 두 회차 중앙값이며, PC 전체 RAM 사용량이나 장기 peak가 아니다.

처음 `multiprocessing.spawn`으로 만든 프로토타입은 trainer/PyTorch/CUDA까지 자식에서
불러와 메모리를 더 사용했다. 물리 전용 subprocess 진입점으로 교체했고, 초기 결과는
`process_benchmark.json`, 최종 비교는 `process_benchmark_lightweight.json`에 구분했다.
재현 명령은 `python -m measurements.qwop_runtime_diagnosis_20261009.benchmark_processes
--output measurements/qwop_runtime_diagnosis_20261009/process_benchmark_lightweight.json`이다.

기존 checkpoint에 새 `qwop_worker_mode`가 없으면 thread로 복원한다. 새 학습의 환경
설정만 process/6으로 바꾸며, 기존 checkpoint와 결과 파일을 변경하지 않는다. 동일한
학습 설정을 유지해 이전 방식을 실행하려면 `--device cpu --qwop-worker-mode thread
--qwop-workers 2`를 명시한다. 장치 auto의 CUDA 선택 규칙은 그대로이므로 CPU는 명시한다.


## 2026-10-12 bounded_progress 보상

사용자 승인 새 PQN gamma=.999 실험은 `u=clip(torso_distance-original_start_distance,0,150)` 및 `(delta u-.01+20*clean-5*failure_or_timeout)/170`을 사용한다. 정상 착지는 native gameEnded&&jumpLanded&&!fallen이며 100m 도달로 대체하지 않는다. 매 프레임 signed progress와 시간비용이 있고, 정상 착지의 양수 보너스가 있으며, timeout은 실패로 learning bootstrap0이다. terminal settlement, 시간비용 환급, 자세보상, state injection은 없다.

원본 시작에서는 u0=0이므로 undiscounted 총합 `(uT-.01*T+20*clean-5*failure)/170`은 [-80/170,1] 안에 있다. gamma가 [0,1]이면 할인된 progress 합은 u들의 가중평균으로 [0,150] 안에 있고, 시간비용과 terminal 보너스의 범위로부터 시작점의 할인 수익도 같은 범위에 있다. 이 범위는 Q clipping이나 모든 중간 상태 잔여 수익에 대한 [-1,1] 주장과 다르다. 최악을 정확히 -1로 맞추거나 기존 50s=1/250s=0 endpoint를 유지하지 않는다.

150m cap과 시작점 아래 clipping, 고정 양수 scale, timeout 처리 때문에 예전 uncapped progress와 완전히 같지 않으며, PBRS 정책 불변성이나 완주/최적성 보장은 주장하지 않는다. 신경망 구조, optimizer 기본 초기화와 물리는 유지한다. 과거 frozen source/checkpoint는 변경하지 않는다.

### 보상 규모 대조 검증

`qwop_bounded_learning_scale` 기본값 1은 위의 정규화된 즉시 보상을 그대로 학습한다. 사용자 승인 규모 대조 실험은 이 값만 170으로 바꿔 `delta u-.01+20*clean-5*failure_or_timeout`을 PQN에 전달한다. 물리, 관측, 성공/실패 판정과 `episode_returns`는 같으며, `train/episode_return`과 `eval/ep_return`은 계속 /170한 보고용 성과다. 이 실험의 학습 episode reward 합 및 시작 discounted return 범위는 [-80,170]이고, 보고용 episode return 범위는 [-80/170,1]이다. 따라서 학습 return 자체가 [-1,1]이라고 설명하지 않는다. 신경망 출력 가중치, bias, sigmoid, 학습률은 변경하지 않는다. 동일 seed와 설정의 기존 중지 실험과 동일 프레임 구간을 비교하여 보상 규모 가설을 검증한다.

### Completion priority 후속 보상

보상 규모 복원 후 완주가 나타났지만 final은74.4m timeout이었다. 새 `completion_priority`는 `u=clip(torso_distance-original_start_distance,0,100)`을 사용하고 native clean terminal에서만 달성 진행도를100으로 인정한다. 학습 reward는 `delta achieved_progress-.02/frame+100*clean-50*failure_or_timeout`이다. 매 프레임 signed progress와 비용을 주며, nativeclean bonus, 실제 실패 및 timeout penalty를 강화한다. 100m 이후 진행 보상을 늘리지 않아 착지 전 초과 거리를 쌓는 행동의 보상 이점을 없앤다. 정상착지 판정과 물리/관측은 그대로다. 끝에서 주는 progress completion credit은 양수이며, 누적 시간 비용을 환급하지 않는다.

보고용 episode return은 raw 학습보상 합 /200이다. Clean은 `1-T/10000`으로 [.25,1] 범위, failure는 `(u-.02*T-50)/200`으로 [-1,.25) 범위다(T>=1, H7500). 따라서 undiscounted 전체 episode에서 모든 nativeclean은 모든 failure/timeout보다 높고, clean끼리는 torso overshoot와 무관하게 빠른 착지가 우선이다. 학습 raw return 및 original-start discounted return 범위는 [-200,200]이다. **gamma .999 discounted objective에는 clean/failure 순위의 전역 보장을 주장하지 않는다.** 이것은 보고용의 원래 50초=1/250초=0 공식을 보존하지 않으며, PBRS 정책 불변성·최적성·안정적 학습을 보장하지 않는다. 보상만으로 Q 과대평가가 해소된다는 주장도 하지 않는다. gamma/모델/초기화/optimizer/탐색/rollout 설정을 유지해 한 번의 fresh 실험으로 검증한다.


## landing_dense (fresh reward revision, 2026-10-12)

Original-start distance is reset observation[0]*100. Set u=clip(torso-original_start,0,150), z=u+20*clip((u-80)/30,0,1). Each physical frame raw learner reward is delta z-.01+20*native_clean-5*failure_or_timeout. Forward progress from80 to110m earns5/3 per meter; backward movement reverses the same credit. Outside that zone the slope is1. No posture/state changes, no native-clean distance topup, no terminal time refund. Native clean is gameEnded && jumpLanded && !fallen. Timeout7500 has learning bootstrap0.

Reported episode return is raw sum/190, in[-80/190,1]. The same bound applies to original-start discounted reward sum/190 for gamma in[0,1]: z starts0 and remains[0,170], so summation by parts bounds the discounted signed potential differences in[0,170]; time costs sum no less than-75, terminal penalty no less than-5 and bonus at most20. These are start-return bounds, not all-state Q bounds; Q outputs remain ordinary default linear. No policy invariance, strict clean-over-failure ordering, or optimality guarantee. Gamma.999 and all PQN hyperparameters are retained. Relative to the successful bounded150 raw-scale control, only the added signed finish-zone potential and reporting denominator change; relative to completion_priority, cap/time/terminal coefficients also change.
