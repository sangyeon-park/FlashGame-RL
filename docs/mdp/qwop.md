# QWOP: 원본 엔진 상태, 네 개의 키, 달리기 보상

**수정 위치:** 관측은 [state.py](../../envs/qwop/html/state.py), 기본 run 보상은 [reward.js](../../envs/qwop/html/reward.js)의 `RUN TASK` 구역, H·V·제어 margin은 [qwop_env.json](../../configs/games/qwop_env.json). 기존 Python task는 [reward.py](../../envs/qwop/html/reward.py)에서 수정한다. [편집 예시](../../envs/README.md)도 참고한다.

환경 ID는 `qwop`, Gymnasium ID는 `FlashGameRL/QWOP-v0`다. 이 비교 게임은 로컬에 보존한 HTML5 JavaScript와 Box2D를 실행한다. 기본 backend는 **Chrome**, 기본 task는 **run**, 제한은 **7500프레임**이다. Python 모델을 CUDA에서 실행해도 QWOP의 물리는 Chrome의 CPU world에서 계산한다.

주요 코드: [game update](../../games/qwop/html/runtimes/adapter.js), [원본 관측 export](../../envs/qwop/html/native_state.js), [native frame reward](../../envs/qwop/html/reward.js), [task별 보상 수식](../../envs/qwop/html/reward.py), [환경/백엔드 선택](../../envs/qwop/html/env.py), [기본 설정](../../configs/games/qwop_env.json).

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

에이전트 관측 `o=f(S)`는 기본 **253차원**이다. 원본 엔진은 기존 288필드를 export하고, 보상 계산 후 state.py에서 35필드를 제외한다. 많은 solver cache를 포함하지만 전체 Box2D 상태를 직렬화한 것이 아니다. 따라서 **253차원 관측의 엄밀한 Markov 완전성은 보장하지 않는다**. 전체 simulator의 MDP와 이 관측을 사용하는 학습 문제를 분리해 설명하며, 관측 기준으로는 숨겨진 엔진 상태를 가진 POMDP로 볼 수 있다. 단순 frame stack만으로 완전성 증명이 생기지는 않는다.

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

한 step 동안 네 키의 누름 상태를 고정한다. Q/W를 동시에 누르면 Q가, O/P를 동시에 누르면 O가 우선한다. 기본값은 기존의 16행동을 유지한다.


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

## 4. 기본 253차원 관측의 전체 배치

인덱스는 0부터이며 float32로 반환한다. clip하지 않는다. 원본 physics는 float64다. 아래는 **모델 입력**이며, 내부 native export의 288 인덱스와 구분한다.

| 인덱스 | 개수 | 내용 |
|---|---:|---|
| 0–83 | 14×6=84 | 신체/장애물의 위치·각도·속도 |
| 84–215 | 12×11=132 | 관절 각도·motor·limit·cache |
| 216–229 | 14 | 각 body의 track 접촉 여부 |
| 230–243 | 14 | 각 body의 hurdle 접촉 여부 |
| 244 | 1 | camera_x/20000 |
| 245–249 | 5 | jumped,jumpLanded,fallen,gameEnded,started |
| 250–252 | 3 | score/100, scoreTime/3000, frame/(limit 또는 7500) |

body 순서는 `torso,head,leftArm,leftCalf,leftFoot,leftForearm,leftThigh,rightArm,rightCalf,rightFoot,rightForearm,rightThigh,hurdleBase,hurdleTop`이다. body j의 시작 인덱스는 `6*j`다.

```text
body별 6값:
[ torso_x/1000 또는 (body_x-torso_x)/10,
  y/10, angle/pi, vx/20, vy/20, angular_velocity/10 ]
```

world x를 10으로 나누면 task의 metres이므로 `obs[0]=torso_distance_m/100`이다. torso 이외의 상대 x와 y는 다른 분모를 쓴다. 모든 x값이 미터/100인 것은 아니다.

관절 순서는 `neck,leftShoulder,leftElbow,leftHip,leftKnee,leftAnkle,rightShoulder,rightElbow,rightHip,rightKnee,rightAnkle,hurdleJoint`다. 관절 j의 시작은 `84+11*j`다.

```text
joint별 11값:
[ angle/pi, (angular_velocity_B-angular_velocity_A)/10,
  motorSpeed/10, lowerAngle/pi, upperAngle/pi,
  enableMotor, enableLimit,
  pivotForce.x/100, pivotForce.y/100, motorForce/100, limitForce/100 ]
```

leftHip는 117–127이며 motor speed는 obs[119], rightHip motor speed는 obs[174]다. action 1(Q)의 첫 프레임에는 각각 -0.25,+0.25가 기록된다. [전체 인덱스별 이름과 실제 값](examples/qwop.json)을 나란히 볼 수 있다.

이번에 제외한 35개는 다음과 같다.

| 제외한 입력 | 수 | 근거 |
|---|---:|---|
| QDown/WDown/ODown/PDown | 4 | 다음 action으로 모두 덮어쓴다. 과거 입력의 지속 효과는 실제 관절 설정에 남는다. |
| 각 body의 sin(angle),cos(angle) | 28 | 남긴 angle/pi로 계산할 수 있다. 추가 정보는 없지만 신경망에 유용한 표현일 수는 있다. |
| floor[0..2].x/1000 | 3 | 바닥 조각은 같은 높이·회전·모양·마찰의 정적 직사각형이며 수평 위치만 재배치한다. |

카메라 x, 접촉, 관절 제약 및 solver cache는 유지한다. 타일 이음매의 접촉 처리까지 완전히 같다는 의미나 축소 관측의 Markov 완전성 증명은 아니다. **관측만 투영하고 게임 물리·보상·종료·내부 floor 상태는 바꾸지 않는다.** 학습 성능은 별도 실험으로 비교해야 한다. 자세한 근거와 추가 후보는 [관측 축소 검토](qwop_observation_review.md)에 정리했다.

기존 checkpoint는 288차원 입력을 복원해서 평가·resume한다. 신규 checkpoint에는 `qwop_observation_features`로 입력 선택과 순서를 저장한다. raw 통신과 reward wrapper 내부는 계속 native 288차원을 사용한다.

## 5. 기본 run 보상: 높이 × 수직성 × 제어 힘 × 전진 속도

매 프레임 물리를 진행한 뒤, 자동 reset **이전**의 신체로 계산한다. 네 점수는 곱하므로 머리가 낮거나 몸통이 뒤집히면 속도가 빨라도 높은 점수를 받기 어렵다. 프레임 보상은 `[0,1]`이다. 종료 프레임에도 같은 식을 쓰며 별도의 진행량·시간 비용·완주 보너스·실패 페널티·종료 정산은 없다.

```text
h = (바닥 충돌 도형 윗면 y - 머리 몸체 중심 y) / 10
u = -sin(torso.angle)
v = (.04 * 30 / 10) * sum(body.mass * body.vx) / sum(body.mass)
e_i = joint.m_motorForce / (joint.maxMotorTorque * control_margin_ratio)

R_h = 10 ** -(max(H-h,0) / (H/4))**2
R_u = clip((u+1)/1.9, 0, 1)
R_c = .8 + .2 * mean(max(0, 1-e_i**2))
R_m = (1 + 5*clip(v/V,0,1)) / 6
reward = R_h * R_u * R_c * R_m
```

**높이:** QWOP y는 아래로 증가한다. 바닥 중심 `10.74275`에서 충돌 도형 반높이 `1.6`을 빼면 윗면은 `9.14275`다. 초기 머리 중심은 `-5.621802929…`이므로 머리 높이는 약 **1.476455m**다. 머리 끝이 아닌 물리 몸체의 중심을 사용한다. `H=1.3m` 이상이면 높이 점수는 1이고, 1.2m이면 **0.804128**, 1.0m이면 **0.140582**, 0.975m이면 **0.1**이다. H는 보상 포화 기준이며 낙상 종료 기준으로 사용하지 않는다.

**수직성:** 몸통의 긴 축은 로컬 x축이다. 머리 방향이 위를 향하는 `angle=-π/2`에서 u=1, 수평 0 또는 π에서 u=0, 거꾸로 π/2에서 u=-1이다. 대응 점수는 각각 **1, 0.526316, 0**이다. 초기 angle 약 -1.25145에서는 u≈0.94944로 이미 포화한다. 각도를 reset 자세와 비교하지 않는다.

**제어 힘:** 양쪽 어깨·엉덩이·무릎, 총 6개를 고정 대상으로 한다. 원본 `m_motorForce`는 실제 모터 토크이므로 dt로 다시 나누지 않는다. 키 누름이나 목표 motorSpeed로 대신 측정하지 않는다. 키를 놓고 목표 속도가 0이어도 자세를 유지하는 토크를 썼다면 포함한다. 관절 구속력·접촉력·비활성 팔꿈치·머리 자동 안정화 토크는 제외한다.

| 모터 | 원본 토크 상한 | 0 토크의 개별 점수 | 상한 또는 -상한의 개별 점수 |
|---|---:|---:|---:|
| 왼/오른 어깨 | 1000 | 1 | 0 |
| 왼/오른 엉덩이 | 6000 | 1 | 0 |
| 왼/오른 무릎 | 3000 | 1 | 0 |

6개 모두 토크 0이면 R_c=1, 모두 상한이면 0.8, 모두 상한의 절반이면 0.95다. 상한과 몸체 질량은 원본 엔진에서 읽어 각 reset world에 캐시한다. 종료 직후 모터가 disable되어도 마지막 물리 step에서 쓴 토크를 계산한다.

**속도:** 신체 12개만 포함한다. torso/head와 양쪽 위팔·아래팔·허벅지·종아리·발이다. 총 질량은 **103.0775**이고 장애물·바닥은 제외한다. 무거운 몸체의 속도가 COM 속도에 더 크게 기여한다. native vx의 단위는 Box2D 시간 기준이므로 게임 미터(`/10`)와 표시 시간(`.04*30`)을 함께 변환한다. 모든 몸체의 native vx가 10이면 게임 속도는 **1.2m/s**다. 관측의 native vx나 기존 torso velocity metric의 단위를 바꾸지는 않는다.

`V=100/45.530=2.1963540522732266m/s`는 [QWOP HTML5 100m 인증 기록](https://www.speedrun.com/qwop/runs/y9vk0k2m)의 평균 속도를 포화 기준으로 채택한 **고정 설계값**이다. 2026-10-13 확인 당시 인증 1위 기록이며, 해당 주자의 순간 COM 속도나 게임에서 가능한 최대 속도를 측정한 값은 아니다. 출처·확인일·계산식을 resolved config에 저장하고 학습 중 조회하거나 자동 갱신하지 않는다. 정지/후진은 R_m=1/6, V/2는 7/12, V 이상은 1이다.

다음은 실행 궤적이 아닌 **공식 계산 예시**다. 모두 몸통 수직, 높이≥H를 가정한다.

| 상태 | R_h | R_u | R_c | R_m | 프레임 보상 |
|---|---:|---:|---:|---:|---:|
| 정지, 토크 0 | 1 | 1 | 1 | 1/6 | 0.166667 |
| V/2, 여섯 토크 모두 상한의 절반 | 1 | 1 | .95 | 7/12 | 0.554167 |
| V 이상, 여섯 토크 모두 상한 | 1 | 1 | .8 | 1 | .8 |
| 높이 1.0m, V, 토크 0 | .140582 | 1 | 1 | 1 | .140582 |

원문의 [HumanoidBench Run 구현](https://github.com/carlosferrazza/humanoid-bench/blob/main/humanoid_bench/envs/basic_locomotion_envs.py)과 [dm_control tolerance](https://github.com/google-deepmind/dm_control/blob/main/dm_control/utils/rewards.py)의 Gaussian/linear/quadratic 정의를 따른다. **유지한 계수**는 높이 margin H/4와 margin 점수 .1, 수직성 기준 .9와 margin1.9, 제어 점수 `[.8,1]`, 이동 점수 `(1+5·move)/6`, 최종 곱이다. **QWOP에 맞춘 항목**은 H=1.3m, V=100/45.530, local x축의 상방 방향, 30Hz 속도 변환, 실제 모터 토크/각 상한, 제어 margin 비율1이다. 원문의 절대 force margin10을 그대로 적용하지 않는다.

`best.pt`는 평가 에피소드들의 **평균 보상 합(ep_return)**이 가장 큰 모델이다. 유한값만 허용하고 동점이면 이전 best를 유지한다. 완주를 best의 자격 조건으로 요구하지 않는다. 별도로 완주율·torso 거리·100m 통과 시간·정상 착지 완료 시간·`mean_step_reward`를 보고한다. 마지막 값은 **전체 평가 보상 합 / 전체 평가 물리 프레임 수**다. 누적 return은 생존 길이도 반영하므로 빠른 완주 순위와 같지 않을 수 있다. 기존 checkpoint의 task와 best 기준은 저장된 값을 유지한다.

## 6. 기존 completion_distance 보상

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

앞선 프레임 보상 합은 `Φ_previous-Φ₀`라서 최종 정산까지 더하면 J가 된다. 중간에는 앞으로 가면 양수, 뒤로 가면 음수 보상이다. 이 task에는 매 프레임 시간 패널티가 없다. 설정에 남아 있는 `qwop_time_penalty=.01`은 다른 task의 옵션이며 run과 completion_distance 수식에는 들어가지 않는다. 보상 tensor는 float32라 실제 합에는 작은 반올림 오차가 있을 수 있다.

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

## 7. 다른 task의 수식과 단위

기본값은 run이며 다른 mode는 명시적으로 선택한다. 아래 `clean/failure`는 terminal에서만 1, Δ는 전후 차이다. 이 표의 `H`는 completion horizon이며 run의 머리 높이 H와 구분한다. `u=clip(d-d₀,0,cap)`이다.

| task | 학습 보상 | episode reporting |
|---|---|---|
| progress | Δmin(d,cap)-time_penalty + success_reward·clean + death_reward·failure; cap=None이면 d 그대로 | 학습 보상 합 |
| completion_time | 매 프레임 -1/H; clean terminal +1; 실패 terminal -(H-F)/H; terminal에서 Φ=0인 potential 차 | clean `1-F/H-Φ₀`, 실패 `-1-Φ₀`; potential_scale=0이면 보정 없음 |
| bounded_progress | scale·(Δu-.01+20·clean-5·failure)/170; cap150 | scale 적용 전 합; 학습 합과 다를 수 있음 |
| landing_dense | Δz-.01+20·clean-5·failure, `z=u+20*clip((u-80)/30,0,1)`, cap150 | 학습 합/190 |
| completion_priority | Δachieved-.02+100·clean-50·failure, cap100, clean terminal achieved=100 | 학습 합/200 |


completion_distance/bounded_progress/landing_dense/completion_priority은 현재 Chrome repeat1과 7500 horizon 등을 요구한다. task 선택만 바꾼 뒤 임의로 모든 옵션을 조합하면 validator가 거부할 수 있다. [task 코드](../../envs/qwop/html/tasks.py)와 [설정 validator](../../configs/schema.py)에 정확한 제약이 있다.

## 8. 실제 초기 상태의 여섯 프레임

[전체 JSON](examples/qwop.json)은 Chrome, 원래 reset, seed 27, 행동 `[0,1,3,5,0,8]`이다. 문서 예시 추출에는 worker 1/thread를 사용했으며 기본 실행 설정의 worker 6/process와 구분한다. 아래는 반올림한 수치다.

| 프레임 | 행동 | torso 거리(m) | 머리 높이(m) | R_c | run 보상 |
|---:|---|---:|---:|---:|---:|
| 0 | reset | 0.25111726 | 1.476455 | 1.000000 | — |
| 1 | 없음(0) | 0.25110588 | 1.474869 | 1.000000 | 0.166666672 |
| 2 | Q(1) | 0.25025524 | 1.469969 | 0.828773 | 0.138128921 |
| 3 | QW(3) | 0.24971416 | 1.463001 | 0.817843 | 0.136307135 |
| 4 | QO(5) | 0.25147471 | 1.458955 | 0.832556 | 0.138759285 |
| 5 | 없음(0) | 0.25297506 | 1.453606 | 0.896252 | 0.149375349 |
| 6 | P(8) | 0.25443658 | 1.447057 | 0.903627 | 0.150604531 |

이 작은 구간에는 종료가 없다. 초기에는 몸이 공중에 있어 내부 모터만으로 신체 전체 COM의 수평 운동량을 크게 만들지 못하며 속도 점수는 약 1/6이다. 첫 프레임의 높이·수직성은 모두 포화하고 제어 점수≈1이므로 보상≈0.166667이다. Q 입력 다음 프레임에는 실제 모터 사용으로 R_c≈0.828773이 되어 보상≈0.138129다. JSON에는 각 프레임의 높이·COM 속도·네 점수와 native float64 계산값을 함께 저장한다. 반환 reward는 float32라 작은 반올림 차이가 있다. reset 행의 계산값은 참고용이며 reset에서 보상을 지급하지 않는다. torso 실수 거리와 원본 반올림 score는 구분한다.

## 9. 종료, 반복 행동, batch

원본 사망/착지는 `terminated=True`다. run과 유한 completion task의 자체 deadline도 공개 API에서 `terminated=True`, `info['termination_reason']='task_timeout'`이다. legacy raw backend가 이를 truncated로 보고하더라도 공개 adapter에서 task terminal로 정리한다. learner의 timeout bootstrap은 0이다.

`gym.wrappers.TimeLimit`처럼 task 바깥에 추가한 제한은 `truncated=True`이며 종료 관측으로 bootstrap해야 한다. progress task의 설정 시간 제한도 truncation이다. intrinsic 7500 deadline과 외부 실행 제한을 구분한다.

repeat2를 지원하는 task/설정은 같은 키를 최대 두 실제 프레임 유지한다. 첫 프레임에 종료한 world는 두 번째 프레임에 다음 episode를 진행하지 않는다. `transition_frames`는 실제 1 또는 2이며 PPO의 할인/GAE는 frame duration을 사용한다. 기본 run은 repeat1이고, Chrome PPO의 명시적인 repeat2도 가능하다. completion_distance는 repeat1만 지원한다.

Tensor backend의 active_mask가 false인 world는 정지한다. scalar는 자동 reset하지 않고 vector는 same-step reset하므로 vector의 reset obs로 terminal value를 계산하지 않는다. 종료 관측과 mask는 [공통 API](../API.md)를 따른다.

```python
import flashgame_rl
env = flashgame_rl.make('qwop', qwop_workers=1, qwop_worker_mode='thread')
obs, _ = env.reset(seed=27)
obs, reward, terminated, truncated, info = env.step(5)  # Q+O
env.close()
```

이 문서의 수치는 모델 환경의 transition 기록이며 원본 화면에서 정책을 실행한 성공 기록은 아니다. 자산 식별자는 [provenance](../../games/qwop/html/assets/provenance.json), 이전 backend/원본 대조 범위는 [이관 검증](../migration/IMPLEMENTATION.md)을 참조한다.


## humanoid와 humanoid+time

기존 run 보상의 공개 이름은 `humanoid`이며 `run`도 계속 같은 의미로 사용할 수 있다. `humanoid+time`은 기존 높이×수직성×제어×속도에서 매 실제 물리 frame에 기본0.06을 뺀다. 종료 frame 포함, reset 비용 없음, 별도 clipping 없음, reward범위[-.06,.94]. H/V/상태/물리/종료는 동일하다. 설정은 `--humanoid-time-cost` 또는 `qwop_humanoid_time_cost`다. [수식·한계·실험 명령](../comparisons/humanoid_time.md)을 참고한다. 작은 비용만으로 최단완주 목적이 보장되는 것은 아니다.
