# QWOP: 원본 엔진 상태, 네 개의 키, 착지와 거리 보상

**수정 위치:** [state.py](../../envs/qwop/state.py) · [reward.py](../../envs/qwop/reward.py) · [편집 예시](../../envs/README.md). 아래 관측 표와 수치는 기본 정의를 설명한다.

환경 ID는 `qwop`, Gymnasium ID는 `FlashGameRL/QWOP-v0`다. 이 비교 게임은 로컬에 보존한 HTML5 JavaScript와 Box2D를 실행한다. 기본 backend는 **Chrome**, 기본 task는 **completion_distance**, 제한은 **7500프레임**이다. Python 모델을 CUDA에서 실행해도 QWOP의 물리는 Chrome의 CPU world에서 계산한다.

주요 코드: [game update](../../games/qwop/runtimes/adapter.js), [원본 관측 export](../../envs/qwop/native_state.js), [native frame reward](../../envs/qwop/reward.js), [task별 보상 수식](../../envs/qwop/reward.py), [환경/백엔드 선택](../../envs/qwop/env.py), [기본 설정](../../configs/games/qwop_env.json).

## 1. Simulator MDP와 학습 관측을 구분하기

정확한 simulator 상태 S는 다음을 포함한다.

| 영역 | 상태에 필요한 정보 |
|---|---|
| Box2D world | 신체·장애물·바닥의 위치/속도/각도, 관절, 접촉, 힘/토크 |
| 수치 엔진 | contact manifold impulse, joint cache, sleep/sweep, broadphase, solver 순서와 이전 dt 등 |
| 게임 | Q/W/O/P 누름, jumped/jumpLanded/fallen/gameEnded, 카메라와 이동 바닥 |
| 유한 task | 프레임 수, 초기 거리/Φ, 직전 Φ, 보상 wrapper의 상태 |
| 통계 재현 | 누적 return, 원본 score와 scoreTime |

행동을 지정하고 원본 엔진을 한 프레임 진행하는 결정적 전이가 P다. 시작 분포 ρ₀는 원본의 초기 신체·관절·지형으로 만든 world다. 임의 pose reset은 기본 API에 없다. seed는 world를 랜덤화하지 않는다. random-policy 평가의 seed는 **행동** 난수에 적용된다. 고정 행동열이라도 Chrome/Node/embedded의 삼각함수 하위 비트 차이는 긴 궤적에 영향을 줄 수 있어 backend도 재현 설정이다.

에이전트 관측 `o=f(S)`는 288차원 압축 내부 상태다. 많은 solver cache를 포함하지만 전체 Box2D 상태를 직렬화한 것이 아니다. 따라서 **288차원의 엄밀한 Markov 완전성은 보장하지 않는다**. 전체 simulator의 MDP와 이 관측을 사용하는 학습 문제를 분리해 설명하며, 관측 기준으로는 숨겨진 엔진 상태를 가진 POMDP로 볼 수 있다. 단순 frame stack만으로 완전성 증명이 생기지는 않는다.

## 2. 행동: Discrete(16)의 키 마스크

```text
a = Q + 2*W + 4*O + 8*P    # 각각 0 또는 1
```

| a | 키 | a | 키 | a | 키 | a | 키 |
|---:|---|---:|---|---:|---|---:|---|
| 0 | 없음 | 4 | O | 8 | P | 12 | OP |
| 1 | Q | 5 | QO | 9 | QP | 13 | QOP |
| 2 | W | 6 | WO | 10 | WP | 14 | WOP |
| 3 | QW | 7 | QWO | 11 | QWP | 15 | QWOP |

한 step 동안 네 키의 누름 상태를 고정한다. Q/W를 동시에 누르면 Q가, O/P를 동시에 누르면 O가 우선한다. 중복 효과가 있어도 16행동을 유지한다.

| 입력 | 오른 hip motor | 왼 hip motor | 오른 knee motor | 왼 knee motor |
|---|---:|---:|---:|---:|
| Q | +2.5 | -2.5 | O/P에 따름 | O/P에 따름 |
| W | -2.5 | +2.5 | O/P에 따름 | O/P에 따름 |
| O | Q/W에 따름 | Q/W에 따름 | +2.5 | -2.5 |
| P | Q/W에 따름 | Q/W에 따름 | -2.5 | +2.5 |

단위는 rad/s다. Q/W는 shoulder ±2와 elbow ±10도 설정한다. 실제 힘 적용은 원본 motor enable/torque 제한을 따른다. Q/W가 없으면 hip·shoulder motorSpeed를 0으로 하지만 elbow motorSpeed를 이 분기에서 0으로 덮어쓰지는 않는다.

O는 hip 제한을 왼쪽 `[-1,1]`, 오른쪽 `[-1.3,0.7]`로 설정한다. P는 왼쪽 `[-1.5,0.5]`, 오른쪽 `[-0.8,1.2]`다. **키를 떼어도 hip 제한이 원래대로 돌아가지 않는다.** 마지막 행동만으로 현재 제한을 복원할 수 없어 관측에 실제 lower/upperAngle을 넣는다.

FastTD3는 learner 내부의 연속 latent 네 값에 `latent>0`를 적용해 같은 키 마스크로 변환한다. 게임이 받는 행동 공간은 여전히 Discrete(16)이다.

## 3. 한 프레임이 진행되는 순서와 시간

1. 입력 Q/W/O/P 플래그를 설정한다.
2. pause/종료가 아니면 `scoreTime += 1/30`.
3. 이전 카메라 x를 이용해 이동 바닥 타일의 물리 좌표를 갱신한다.
4. 넘어지지 않았다면 머리에 `torque=-4*(head_angle+0.2)`를 가한다. 키에 따라 관절 motor/limit를 설정한다.
5. `world.step(0.04,5,5)`로 Box2D를 진행한다. 원본 contact callback이 jumped/fallen/jumpLanded를 갱신한다.
6. 카메라를 이동하고, 착지 전에는 `score=round(torso_world_center_x)/10`을 계산한다.
7. jumpLanded 또는 fallen이면 원본 endGame을 실행한다. 보상·관측·통계를 반환한다.

**표시/게임 시계는 1/30초, 물리 dt는 0.04초**다. 둘을 1/30으로 통일하면 다른 물리가 된다. 1500프레임은 task의 표시 시간 50초이지만 물리 적분 시간은 60초다. 문서의 완료 시간은 프레임/30이다. 관측 body velocity는 원본 물리 엔진의 시간 단위를 쓰며 displayed metres/scoreTime로 다시 계산한 속도가 아니다.

원본 worldScale=20, sandPitAt=20000이다. 원본 착지 callback은 contact의 최대 x를 사용한다. 픽셀 좌표가 `sandPitAt-220`보다 커지는 조건에서 jumped를 세우고 `sandPitAt`보다 큰 조건에서 jumpLanded를 세운다. 원본의 fixture 순서·발 조건을 그대로 실행하므로 단순히 torso의 x가 100m 이상인지 검사하는 것과 다르다. 팔/머리 등의 원본 넘어짐 contact도 그대로 유지한다.

**성공 = gameEnded AND jumpLanded AND NOT fallen**이다. 넘어져서 jumpLanded도 true가 된 경우는 성공이 아니다. torso distance 100m 통과만으로도 성공은 아니다.

## 4. 288차원 관측의 전체 배치

인덱스는 0부터이며 float32로 반환한다. clip하지 않는다. 원본 physics는 float64다.

| 인덱스 | 개수 | 내용 |
|---|---:|---|
| 0–111 | 14×8=112 | 신체/장애물 14개의 위치·각도·속도 |
| 112–243 | 12×11=132 | 관절 12개의 각도·motor·limit·cache |
| 244–257 | 14 | 각 body의 track 접촉 여부 |
| 258–271 | 14 | 각 body의 hurdle 접촉 여부 |
| 272 | 1 | camera_x/20000 |
| 273–275 | 3 | floor 타일 x/1000 |
| 276–284 | 9 | QDown,WDown,ODown,PDown,jumped,jumpLanded,fallen,gameEnded,started |
| 285–287 | 3 | score/100, scoreTime/3000, frame/(limit 또는 7500) |

body 순서는 `torso,head,leftArm,leftCalf,leftFoot,leftForearm,leftThigh,rightArm,rightCalf,rightFoot,rightForearm,rightThigh,hurdleBase,hurdleTop`이다. body j의 시작 인덱스는 `8*j`다.

```text
body별 8값:
[ torso_x/1000 또는 (body_x-torso_x)/10,
  y/10, angle/pi, sin(angle), cos(angle),
  vx/20, vy/20, angular_velocity/10 ]
```

world x를 10으로 나누면 task의 metres이므로 `obs[0]=torso_distance_m/100`이다. torso 이외의 상대 x와 y는 다른 분모를 쓴다. 모든 x값이 미터/100인 것은 아니다.

관절 순서는 `neck,leftShoulder,leftElbow,leftHip,leftKnee,leftAnkle,rightShoulder,rightElbow,rightHip,rightKnee,rightAnkle,hurdleJoint`. 관절 j의 시작은 `112+11*j`다.

```text
joint별 11값:
[ angle/pi, (angular_velocity_B-angular_velocity_A)/10,
  motorSpeed/10, lowerAngle/pi, upperAngle/pi,
  enableMotor, enableLimit,
  pivotForce.x/100, pivotForce.y/100, motorForce/100, limitForce/100 ]
```

예를 들어 leftHip는 j=3이므로 145–155를 차지하고 motor speed는 obs[147]이다. 오른 hip motor speed는 obs[202]다. action 1(Q)의 첫 프레임에는 각각 -0.25,+0.25가 기록된다. 289차원 curriculum은 마지막 obs[288]에 episode의 mix를 추가한다. [전체 인덱스별 이름](examples/qwop.json)의 `observation_schema`와 값을 나란히 볼 수 있다.

## 5. 기본 completion_distance 보상

`d_t`는 torso 거리(m), `Φ_t=clip(d_t/100,0,1)`, `Φ₀`는 reset의 초기 potential이다. 초기 torso 위치는 0m가 아니므로 Φ₀를 무조건 0으로 두지 않는다. `F`는 종료 프레임 수, clean은 위의 원본 성공 조건이다.

episode의 목표 점수 J는 다음과 같다.

```text
clean 성공: J = clip((7500-F)/6000, 0, 1)
사망/timeout: J = -1 + clip(final_torso_distance_m/100, 0, 1)
```

프레임 보상은 아래와 같다.

```text
일반 프레임: r = Φ_next - Φ_previous
종료 프레임: r = J + Φ₀ - Φ_previous
```

앞선 프레임 보상 합은 `Φ_previous-Φ₀`라서 최종 정산까지 더하면 J가 된다. 중간에는 앞으로 가면 양수, 뒤로 가면 음수 보상이다. **기본 task에는 매 프레임 시간 패널티가 없다.** 설정에 남아 있는 `qwop_time_penalty=.01`은 다른 task의 옵션이며 completion_distance 수식에는 들어가지 않는다. 보상 tensor는 float32라 실제 합에는 작은 반올림 오차가 있을 수 있다.

다음은 실행 기록이 아닌 **보상 공식 계산 예시**다.

| 결과 | F/표시 시간 | 최종 거리 | undiscounted J |
|---|---|---:|---:|
| clean | 1500 / 50초 | 원본 성공 | 1 |
| clean | 4500 / 150초 | 원본 성공 | 0.5 |
| clean | 7500 / 250초 | 원본 성공 | 0 |
| 사망 | 임의 프레임 | 40m | -0.6 |
| timeout | 7500 / 250초 | 75m | -0.25 |
| 사망 | 임의 프레임 | 100m 이상 | 0; 성공 플래그는 false |

Φ₀=0.0025, 종료 직전 Φ=0.39, 마지막 거리 40m라면 종료 보상은 `-0.6+0.0025-0.39=-0.9875`다. 앞선 합 0.3875와 합쳐 -0.6이 된다. 종료 보상이 크게 음수여도 앞서 준 진행 보상을 포함한 전체 정산을 읽어야 한다.

J와 `sum γ^t*r_t`는 γ=1에서 같은 목표를 표현한다. 현재 PPO/PQN 기본 γ=0.99이면 할인된 학습 목표가 J와 달라진다. 이 task를 정책 불변 potential shaping이라고 주장하지 않는다. 실패 100m와 매우 늦은 clean의 J가 같은 0일 수도 있으므로 모든 clean을 모든 실패보다 높게 매기는 수식도 아니다.

## 6. 다른 task의 수식과 단위

기본값은 위 task이며 다른 mode는 명시적으로 선택한다. 아래 `clean/failure`는 terminal에서만 1, Δ는 전후 차이다. `H`는 completion horizon, `u=clip(d-d₀,0,cap)`이다.

| task | 학습 보상 | episode reporting |
|---|---|---|
| progress | Δmin(d,cap)-time_penalty + success_reward·clean + death_reward·failure; cap=None이면 d 그대로 | 학습 보상 합 |
| completion_time | 매 프레임 -1/H; clean terminal +1; 실패 terminal -(H-F)/H; terminal에서 Φ=0인 potential 차 | clean `1-F/H-Φ₀`, 실패 `-1-Φ₀`; potential_scale=0이면 보정 없음 |
| bounded_progress | scale·(Δu-.01+20·clean-5·failure)/170; cap150 | scale 적용 전 합; 학습 합과 다를 수 있음 |
| landing_dense | Δz-.01+20·clean-5·failure, `z=u+20*clip((u-80)/30,0,1)`, cap150 | 학습 합/190 |
| completion_priority | Δachieved-.02+100·clean-50·failure, cap100, clean terminal achieved=100 | 학습 합/200 |
| curriculum | `(1-mix)*dense + mix*100*finite` | 혼합 학습 보상 합; 관측 289 |

curriculum의 dense는 `100ΔΦ-.01+20clean-5failure`, finite는 completion_time(Φ scale1,H7500)의 프레임 보상이다. mix는 **episode 안에서 고정**되고 다음 reset에서 새 목표 mix를 적용한다. 학습 controller의 최근 성공 기록과 증가 일정은 episode 바깥의 운영 상태다. curriculum 학습은 PQN γ=1 등의 기존 제약을 따른다.

completion_distance/bounded_progress/landing_dense/completion_priority/curriculum은 현재 Chrome repeat1과 7500 horizon 등을 요구한다. task 선택만 바꾼 뒤 임의로 모든 옵션을 조합하면 validator가 거부할 수 있다. [task 코드](../../envs/qwop/tasks.py)와 [설정 validator](../../configs/schema.py)에 정확한 제약이 있다.

## 7. 실제 초기 상태의 여섯 프레임

[전체 JSON](examples/qwop.json)은 Chrome, 원래 reset, seed 27, 행동 `[0,1,3,5,0,8]`이다. 문서 예시 추출에는 worker 1/thread를 사용했으며 기본 실행 설정의 worker 6/process와 구분한다. 아래는 반올림한 수치다.

| 프레임 | 행동 | torso 거리(m) | obs[0] | 보상 |
|---:|---|---:|---:|---:|
| 0 | reset | 약 0.25111726 | 0.0025111726 | — |
| 1 | 없음(0) | 0.25110588 | 0.0025110587 | -0.000000113776 |
| 2 | Q(1) | 0.25025524 | 0.0025025525 | -0.000008506423 |
| 3 | QW(3) | 0.24971416 | 0.0024971417 | -0.000005410730 |
| 4 | QO(5) | 0.25147471 | 0.0025147472 | +0.000017605467 |

이 작은 구간에는 종료가 없으며 현재 reward는 거리 potential 차이다. reset 거리의 표시 값은 float32 obs에서 복원한 근삿값이고 step 이후 거리는 float64 engine metric이다. 첫 보상은 이전 Φ와 다음 거리의 차이로 직접 확인할 수 있다. 원본 score(0.1m 반올림)와 torso 실수 거리도 서로 다른 값이다.

## 8. 종료, 반복 행동, batch

원본 사망/착지는 `terminated=True`다. 유한 completion task의 자체 deadline도 공개 API에서 `terminated=True`, `info['termination_reason']='task_timeout'`이다. legacy raw backend가 이를 truncated로 보고하더라도 공개 adapter에서 task terminal로 정리한다. learner의 timeout bootstrap은 0이다.

`gym.wrappers.TimeLimit`처럼 task 바깥에 추가한 제한은 `truncated=True`이며 종료 관측으로 bootstrap해야 한다. progress task의 설정 시간 제한도 truncation이다. intrinsic 7500 deadline과 외부 실행 제한을 구분한다.

repeat2를 지원하는 task/설정은 같은 키를 최대 두 실제 프레임 유지한다. 첫 프레임에 종료한 world는 두 번째 프레임에 다음 episode를 진행하지 않는다. `transition_frames`는 실제 1 또는 2이며 PPO의 할인/GAE는 frame duration을 사용한다. **현재 기본 completion_distance는 repeat1만 지원한다.**

Tensor backend의 active_mask가 false인 world는 정지한다. scalar는 자동 reset하지 않고 vector는 same-step reset하므로 vector의 reset obs로 terminal value를 계산하지 않는다. 종료 관측과 mask는 [공통 API](../API.md)를 따른다.

```python
import flashgame_rl
env = flashgame_rl.make('qwop', qwop_workers=1, qwop_worker_mode='thread')
obs, _ = env.reset(seed=27)
obs, reward, terminated, truncated, info = env.step(5)  # Q+O
env.close()
```

이 문서의 수치는 모델 환경의 transition 기록이며 원본 화면에서 정책을 실행한 성공 기록은 아니다. 자산 식별자는 [provenance](../../games/qwop/assets/provenance.json), 이전 backend/원본 대조 범위는 [이관 검증](../migration/IMPLEMENTATION.md)을 참조한다.
