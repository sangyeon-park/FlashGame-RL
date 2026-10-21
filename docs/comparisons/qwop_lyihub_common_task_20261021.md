# LYiHub 물리만 교체하는 동일 task 비교: 수정 내용과 ABI 제한

2026-10-21 사용자는 원했던 비교가 LYiHub의 원본 task 재현이 아니라 **LYiHub 물리만 가져오고 기존 reward function 등의 비교 조건을 유지하는 것**이라고 바로잡았다. 기존 LYiHub 실험은 native 진행/완주 보상을 사용했으므로 이 요구를 충족한 실험이 아니다. 해당 결과·checkpoint·동결 소스는 그대로 보존했다.

## 수정한 두 가지 차이

1. **native 유한 시간제한의 value bootstrap:** 새 `LYiHubConfig`는 `timeout_bootstrap=False`다. `BatchEnvironment.bootstrap_termination()` 기본 동작은 기존 task에 그대로 유지하고, LYiHub만 native timeout도 학습 종료 경계로 처리한다. `terminated/truncated` 보고 플래그는 바꾸지 않는다. 공통 trainer와 사전검사 모두 같은 경계를 전달한다. 원본 PPO처럼120초 native timeout의 미래 가치는0이다.
2. **best_fast 저장:** LYiHub evaluator가 `episodes[]` 안에만 주던 종료·시간초과 플래그를 최상위 요약에도 제공한다. 전원 native 성공이면 공통 fastest checkpoint 저장 조건을 통과한다. 시간 기준 metadata도 evaluator의 DLL sim_time 설명을 유지한다. 과거 완료 run의 별도 파일을 임의로 새로 만들어 넣지는 않았다.

과거 checkpoint의 env config에 `timeout_bootstrap`가 없으면 `LYiHubConfig.from_dict()`가 역사적 동작True로 복원한다. 새 실행 기본값과 역사적 재현을 구분하며, 이전 실험의 의미를 조용히 변경하지 않는다.

실제 native W 유지3600step timeout에서 `terminated=False/truncated=True`인 채, constant critic value7을 사용해 target을 확인했다. 수정 경계는 reward-10 그대로, 역사적 경계는`-10+.99*7=-3.07`로 재현됐다. 새 경계는 timeout에서 미래가치를 포함하지 않는다. 보존된 최고 정책을 새 evaluator로 독립 재생해73.166664초 성공과 fastest checkpoint validator 통과도 확인했다.

## 기존 reward를 동일하게 계산할 수 있는가

목표는 기존 V3 설정이다:

`reward = height(head_height_m,1.3) × upright(torso_angle) × control(actual_motor_torque/cap) × clip(vCOM/3,0,1)^2`

speed baseline0,control margin ratio1,추가 착지 보너스·실패-10·진행보상 없음이다. 원래 속도/자세/task와 PPO 설정을 유지해야 한다. native120초 대신 기존7500물리프레임/명목250초 제한도 동일하게 맞추는 대상이다.

[reward.py](../../envs/qwop_lyihub/reward.py)에 이 수식을 분리 구현했다. 실제 HTML5/Flash 보존 궤적 각200개와 경계조건20개, 총420개 입력을 원래 [reward.js](../../envs/qwop/reward.js)의 `qwopRunReward()`에 대조해 speed/네 요인/reward의 최대 절대 차이0을 확인했다. 이는 **같은 물리 telemetry를 주었을 때 수식이 같다**는 검증이며, DLL에서 필요한 값이 나온다는 뜻은 아니다.

고정된 현재 공개 API `RgBodySample`은x,y,angle,velocity_x,velocity_y만 제공하고 `RgFrame`은 점수·시간·게임 플래그 등을 제공한다. 2026-10-21 원격HEAD를 다시 확인했으며 고정 commit `a8b29747c03e297f115975f60b8ba11157a1634f`와 같았다. 새 API가 추가된 다른 최신 commit은 없었다.

| 기존 reward에 필요한 정보 | 현재 DLL 공개 API |
|---|---|
| 몸통 각도·머리 위치 | 제공 |
| 몸체12개 선속도 | 제공 |
| 몸체12개 실제 질량 | **미제공** |
| 모터6개 실제 solved torque | **미제공** |
| 모터별 실제 최대 torque | **미제공** |
| 실제 지면 형상의 윗면 높이 | **미제공** |

따라서 COM 속도와 control 항을 동일하게 계산할 수 없다. key 명령은 실제 solved torque가 아니며, torso velocity는 mass-weighted COM velocity가 아니다. Flash 질량/토크값을 DLL에도 같다고 가정하거나 control을1로 고정하지 않았다. native course의 track center 상수도 실제 floor fixture surface와 같다고 단정하지 않는다.

원래253차원 관측에 있는 angular velocity·joint torque/limit/motor 상태·접촉 정보도 이 ABI로 모두 복원할 수 없다. 따라서 관측까지 포함해 '물리만 바꾸고 나머지는 전부 동일'한 비교도 현재 배포 인터페이스로는 구성할 수 없다. DLL 수정·비공개 내부구조 추출은 수행하지 않았다.

## 현재 상태

**동일 reward 실험은 시작 전 차단했다.** `resolve_config('qwop-lyihub',task='humanoid+speed')`는 누락 telemetry를 명시하며 실패한다. 기존 native reward로 대체하거나 근사 보상으로 시작하지 않는다. 새 학습·resume·자동화 활성화는 없다.

정확한 기존 reward 실험을 진행하려면 공급자가 질량·모터 actual torque/cap·지면 surface를 노출하는 확장 API나 물리 source를 제공해야 한다. 관측까지 동일하게 하려면 joint/angular/contact telemetry도 필요하다. 현재 공개자료만 사용해야 한다면 세 환경 모두에서 계산 가능한 새로운 공통 reward/관측으로 기준 실험까지 다시 구성하는 것이 별도 대안이다. 이는 기존 reward를 유지하는 실험과 다르므로 임의로 실행하지 않았다.

증거는 `measurements/qwop_lyihub_common_task_20261021/`의 `reward_contract.json`, `reward_inputs.json`, `tests.log`, `contract_tests.log`, `reward_parity.py`에 있다. native 계약/과거checkpoint/실제timeout target/fastest validator/저장·평가/회귀 검사를 포함한20개 테스트를 통과했다. 변경 후 공통 reward capability guard도 별도로 재검사했다.

후속으로사용자가COM대신전진위치차분,높이/토크항1고정을승인했다. 이는위의정확한공통reward가아닌별도대체task이며[새실험](qwop_lyihub_displacement_experiment_20261021.md)으로분리했다. 후속통합테스트에서TensorEnv의기본bootstrap메서드가backend위임을가리던경계누락도발견해수정했으며,실제tensor wrapper의7500step timeout까지검증했다. 이전완료run은변경하지않았다.
