# Flash와 HTML5 QWOP의 물리 관계 및 행동 변환

2026-10-20. 원본 시작 상태의 native 상태와 실제 코드, 저장된 정책 재생을 분석했다. 학습/파인튜닝/엔진 수정은 하지 않았다. 실험은 `measurements/qwop_dynamics_mapping_20261020/analyze.py`, 결과는 같은 폴더 `analysis.json`에 있다.

## 핵심 결론

Q/W/O/P의 **수동 모터 명령 의미는 동일**하다. 전체 16개 key mask에서 구동 중인 6관절의 목표속도와 두 고관절의 상하한 4개 필드가 두 엔진에서 정확히 같음을 검사했다. 키를 뒤집거나 0.8배 속도로 누르는 식의 전역 변환이 필요한 상황은 아니다.

차이는 명령의 실제 적용 시점, 자동 제어, 시작 자세/형상, 접촉 solver에 있다. 물리와 상태를 의미 있게 대응시키면서 모든 궤적을 정확히 일치시키는 고정 키 치환·고정 시간 배율은 현재 근거로 정당화되지 않는다. 입력 지연과 관측 의미를 맞추는 근사 변환, 또는 상태에 따라 행동을 고르는 동역학 기반 보정이 더 적합하다.

## 1. 명령 매핑은 identity

| 키 | 오른쪽 hip | 왼쪽 hip | 오른쪽 shoulder | 왼쪽 shoulder |
|---|---:|---:|---:|---:|
| Q | +2.5 | -2.5 | -2 | +2 |
| W | -2.5 | +2.5 | +2 | -2 |

| 키 | 오른쪽 knee | 왼쪽 knee | 왼쪽 hip limits | 오른쪽 hip limits |
|---|---:|---:|---|---|
| O | +2.5 | -2.5 | [-1,1] | [-1.3,0.7] |
| P | -2.5 | +2.5 | [-1.5,0.5] | [-0.8,1.2] |

단위는 모터 목표 angular speed의 원래 엔진 단위다. 두 버전 모두 Q/W 동시에는 Q, O/P 동시에는 O가 우선한다. Q/W가 없으면 hip/shoulder 속도를 0으로, O/P가 없으면 knee 속도를 0으로 쓴다. O/P가 없을 때 hip limit을 초기값으로 복원하지 않으므로 입력 이력도 중요하다. 비활성 elbow/neck/ankle의 motor cache까지 같다는 뜻은 아니다. 비활성 값의 관측 ABI 차이는 기존 html5_motor_scale_v1에서 다룬다.

## 2. 한 프레임 지연: 가장 직접적인 행동 관계

정책이 환경의 반환 관측을 받은 뒤 다음 step에 행동을 보내는 현재 API 기준:

```
HTML5: 관측 → a_t → 키 모터 설정 → 물리 스텝 → 다음 관측
Flash: 관측 → a_t → 이전 모터 설정으로 물리 스텝 → a_t 설정 → 다음 관측
```

Flash `fast_scene.cjs`의 step은 world.Step(.04,5) 뒤 controller(action)을 호출한다. HTML5 `adapter.js`의 updateGame은 키 속도/limits를 쓴 뒤 world.step(.04,5,5)를 호출한다.

원래 시작 상태에서 16개 행동을 첫 프레임에 각각 넣었을 때 body 112개 관측의 행동 간 최대 차이는 Flash 0, HTML5 0.20982945였다. 각 엔진의 자기 시작 상태에서 비교했으며, 동일한 full simulator state를 주입한 실험은 아니다.

Flash를 입력 큐까지 포함해 쓰면 개념적으로:

```
Flash: f_{t+1} = F_F(f_t, pending_t), pending_{t+1} = a_t
HTML5: h_{t+1} = F_H(h_t, a_t)
```

F에는 실제 body state뿐 아니라 solver cache, 접촉·controller 위상 같은 내부 상태가 포함된다. 253개 policy feature가 전체 simulator state와 같다는 뜻은 아니다.

따라서 **HTML5에서 Flash의 입력 지연만 흉내 내려면 1-frame command buffer를 둔다.** 처음에는 neutral, 이후에는 직전 행동을 적용한다. 다만 Flash 관측의 pending motor cache 및 자동 torque 계산 위상까지 같아지는 것은 아니다.

### 지연만 추가한 실측

HTML5 best_fast 가중치는 그대로 두고 실제 HTML5 물리에서 한 프레임 늦게 행동을 적용했다.

| 같은 HTML5 최고 모델 | 결과 |
|---|---|
| 원래 HTML5 | 1,236 frames, 41.20초 완주 |
| HTML5 + 입력만 1프레임 지연 | 1,506 frames, 50.20초 완주, torso 101.36866m |
| 원본 Flash + 기존 관측 캐시 보정 | 2,003 frames, 66.77초에 97.16316m, 미완주 |

한 프레임은 명목 30Hz로 33.3ms이며 실제 physics integration dt는 .04다. 작은 지연도 반복 보행 제어에는 큰 차이를 만든다는 증거다. 그러나 9초 악화를 Flash/HTML5 전체 속도 차이의 인과적 분해로 해석할 수는 없다. 이 실험의 지연 wrapper는 Flash 전체 관측/이력의 에뮬레이터가 아니다. Flash에서 처음부터 학습한 정책의 성능 상한도 의미하지 않는다.

반대로 HTML5 정책을 Flash에 이식할 때는 이미 지난 행동을 더 늦게 보내는 것이 아니라, **현재 pending 명령으로 한 프레임 뒤 상태를 예측하고 그 상태에 대한 다음 행동을 미리 준비하는 방식**이 필요하다. 미리 아는 prerecorded tape는 시간축을 옮길 수 있지만 첫 프레임 초기 pending 상태와 물리 차이는 남는다. closed-loop에서는 미래 상태가 없으므로 예측기가 필요하다.

## 3. 행동 타이밍만으로 맞춰지지 않는 물리 차이

| 항목 | Flash | HTML5 | 의미 |
|---|---|---|---|
| dt / 표시 시간 | .04 / 30Hz | .04 / 30Hz | 단순 25/30 환산 문제 아님 |
| 중력 | 10 | 10 | 동일 |
| motor speed/torque caps | ±2, ±2.5 / 1000,6000,3000 | 동일 | 수동 제어의 단순 출력 축소 아님 |
| head 보정 torque | -400(θ+0.2), 물리 뒤 계산 | -4(θ+0.2), 물리 전 계산 | 자동 feedback 강도와 위상 차이 |
| contact Baumgarte β | 0.2 | 1.0 | 접촉 침투의 위치 보정 차이 |
| 선속도 제한 | 200, solver 이전 | step 변위≤2, dt=.04에서 50, solver 이후 | 한계와 적용 위치 모두 다름 |
| 각속도 제한 | 250, solver 이전 | step 회전≤π/2, dt=.04에서 약39.27, solver 이후 | 같은 형태의 제한 아님 |
| angular sleep tolerance | 0.0111111 | 0.0349066 | 수면 판정도 다름 |
| 질량/관성 | body마다 조금 다름 | 기준 | 전역 배율 하나로 같지 않음 |

속도 제한 수치는 내부 엔진 단위다. Flash clamp는 joint/contact solver 전에 적용되므로 모든 최종 body velocity의 절대 상한이라고 해석하지 않는다. COM 주행 최고속도와도 다르다.

### head torque의 100배가 단위 차이인지 확인

HTML5 physicsBody.applyTorque의 실제 코드가 `body.applyTorque(t)`로 그대로 전달함을 확인했다. 1을 넣으면 body.m_torque가 정확히 1 증가한다. Globals.torqueFactor도 1이다. 따라서 위 100배 계수 차이를 wrapper의 숨은 단위 변환으로 설명할 수는 없다. 다만 feedback 안정화가 강하다고 주행이 반드시 느린 것은 아니다.

### 접촉 보정

두 엔진에서 runtime settings를 직접 읽어 β=.2/1을 확인했다. Flash contact solver는 plain_physics.cjs의 SolvePositionConstraints(b2_contactBaumgarte), HTML5도 같은 역할의 상수를 사용한다. separation을 s라 할 때, 실제 solver의 위치 보정 스칼라 항은 다음과 같다(내부 길이 단위).

```
Flash: C = 0.2 * clamp(s + 0.005, -0.2, 0)
HTML5: C = clamp(1.0 * (s + 0.005), -0.2, 0)
```

계수뿐 아니라 clamp와 곱셈 순서도 다르다. 이 항의 최대 절댓값은 .04 대 .2이지만 유효질량, 회전, 다른 접촉·joint, 반복이 결합되므로 이를 그대로 body 이동량이나 '주행속도 5배'로 해석하면 안 된다. Flash는 positionImpulse를 누적/clamp하고 HTML5는 해당 구현에서 직접 보정하는 차이도 있다. 엔진 전체의 solver·manifold 구현이 다르므로 상수만 같게 해도 exact parity가 보장되지 않는다.

### 시작 자세와 형상

각 엔진의 원래 초기 관측을 비교하면 torso 방향 차이는 약 .026도지만, 오른발 방향 차이는 **9.171도**, 오른 종아리는 -3.558도, 왼 허벅지는 2.342도다. 초기 상태를 무시하고 같은 행동열을 넣으면 첫 접촉부터 달라질 수 있다.

Flash 총 질량은 HTML5의 99.5278%지만 body별 질량 비율은 동일하지 않다. 예를 들어 torso 질량/관성 비율은 1이고 오른 종아리는 질량 .98754, 관성 .97728이다. 이는 단순 전체 force/torque 배율로 맞지 않는다. Floor 높이의 raw 좌표 차이와 body의 절대 y도 있으므로 정책 입력을 대응시킬 때는 floor-relative height가 더 적절하다.

### 현재 최고 궤적에서 속도 clamp의 사용 여부

HTML5 best_fast에서는 두 발이 각각 한 프레임씩 raw 선속도 50에 도달했다. Flash V3 best_fast 최대 raw body speed는 41.9779였다. 최대 angular velocity는 HTML5 14.0106, Flash 15.4425여서 두 궤적 모두 HTML5 angular limit 미만이다. 따라서 각속도 clamp 차이를 현재 기록 차이의 원인으로 제시할 근거는 없다. 선속도 clamp도 두 프레임 관측만으로 전체 속도 차이를 설명하지 않는다.

## 4. 실용적인 이식 방향

### A. 관측 의미와 타이밍부터 맞추기

- 이미 적용한 비활성 motor cache 보정 유지.
- 절대 y 대신 지면 상대 높이, joint reference에 맞춘 상대각 등으로 공통 표현을 정의한다. 학습된 기존 모델에는 입력 ABI를 유지하는 별도 adapter가 필요하다.
- Flash pending 행동과 controller 위상을 포함해 한 프레임 ahead 상태를 예측한 뒤 HTML5 정책을 조회한다. 원본 물리를 변경하지 않는 prediction/input adapter다. head torque/접촉/각 body state를 실제대로 예측해야 하므로 단순 좌표 외삽과는 다르다.

### B. 고정 치환보다 상태 조건부 행동 선택

Flash에서는 지금 선택한 행동이 다음 physics step에 반영되지 않는다. 따라서 한 step 후보들을 비교하면 body 반응 차이가 0일 수 있다. 최소 2-step lookahead가 필요하다.

1. Flash 현재 상태와 pending 행동으로 다음 물리 상태를 예측한다.
2. 그 뒤 적용할 16개 native key mask를 각각 시험한다.
3. 공통 상태 표현에서 HTML5의 목표 전이를 가장 잘 따르는 후보를 고른다.

개념식:

`a_F* = argmin_(a in 0..15) D(T(f_(t+2)(a)), h_target_(t+2))`

T는 floor/body/joint 좌표 의미를 대응시키는 함수다. D에는 전신 pose·velocity, COM 진행, 접촉 패턴을 넣고 특히 넘어짐/착지 실패를 분리해야 한다. 원본 Flash physics와 16-key action space는 그대로 두고 policy output을 보정한다. 정확한 전이 일치를 보장하지는 않으며, 완주 시간과 실제 transition error로 검증해야 한다. 이 controller를 구현/학습한 결과는 이번 조사에 포함되지 않는다.

### C. HTML5에서 Flash와 가까운 학습 분포 만들기

정책을 새로 학습하는 별도 실험이라면 입력 지연, head feedback, 초기 pose/geometry, 접촉·solver 차이를 함께 반영한 training environment가 필요하다. 다만 HTML5 몇 상수만 바꾼 환경을 원본 Flash라고 부르면 안 된다. 최종 검증은 항상 원본 Flash에서 해야 한다. 현재 단계에서는 추가 학습을 시작하지 않았다.

## 소스와 증거

- `games/qwop/flash/fast_scene.cjs`: controller 순서, 수동 키·head torque.
- `games/qwop/html/runtimes/adapter.js`: HTML5 updateGame 및 physics 호출.
- `games/qwop/flash/assets/plain_physics.cjs`: Flash solver/clamp/constants.
- `games/qwop/html/assets/QWOP.min.js`: 내려받은 HTML5 엔진의 실제 wrapper/solver/constants.
- `envs/qwop/html/native_state.js`: 공통 raw 관측 의미.
- `measurements/qwop_dynamics_mapping_20261020/analysis.json`: 16개 명령, runtime settings, 초기 관측, 지연 재생, metadata.
- `measurements/qwop_speed_gap_20261020/html5_on_current_flash.json`: 수정 없는 Flash에서 HTML5 policy 재생.

모든 행동 테스트는 각 엔진의 원래 초기 상태를 사용했다. 같은 full state를 양쪽에 주입해 solver별 한-step 오차를 분리한 검증은 아직 아니다. 특정 파라미터가 학습 성능 차이를 얼마나 설명하는지 확정하지 않는다.
