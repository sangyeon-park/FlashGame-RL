# QWOP-LYiHub: 관측 정규화 + ReLU fresh PPO

사용자가 완료된 raw 관측/Tanh 실험에 이어 관측을 적절히 정규화하고 ReLU로 다시 실험하도록 요청했다. 기존 run은 보존한다. 원본 DLL·C++ 물리/task는 변경하지 않고, 원본 float32 관측에서 정책 입력을 만드는 고정 아핀 변환만 추가했다.

## 정규화 정의

설정 키는 `policy_encoding=physical_units_v1`이다. 과거 체크포인트에서 키가 없으면 `raw_v0`로 복원해 이전 동작을 유지한다. [state.py](../../envs/qwop_lyihub/state.py)가 reset·step·terminal observation에 동일한 변환을 적용하며 평가와 학습이 같은 배치 환경을 쓴다. 보상·종료·점수·DLL 시간·행동은 변환하지 않는다.

원본 규격은40reference units=1physics position unit,400reference units=1race metre다. 물리dt=.04, race clock=1/30초이므로 native velocity1은 race velocity.12m/s다. 아래 표의 `x,y,angle,v`는 이미 원본68차원 관측에 들어간 값이다.

| 항목 | 정책 입력 변환 | 의미 |
|---|---|---|
| 몸체12개 카메라 상대x | `x/10` | race metre |
| 몸체y | `(429.8/40-y)/10` | 트랙 표면 위 높이(m) |
| 각도 | `angle/pi` | π 기준 각도, wrapping 없음 |
| x/y 속도 | `v/25` | 3race m/s를1로 표현 |
| 점수 | `score/100` | classic 코스 길이 기준 |
| 시각 | `sim_time/120` | native episode 제한 기준 |
| 허들·모래 구간 거리 | `distance/1000` | native world position→코스 길이 비율 |
| 네 개 플래그 | 유지 | 0/1 |

다른 모드는 원래 코스 길이110m/39m와 native120초/45초를 적용한다. 이번 학습은 classic만 사용한다. 클리핑·angle wrapping·관측 제거·running mean/variance·reward normalization은 사용하지 않는다. 모든 항목이 고정된 비영 배율을 쓰므로 역 아핀 변환이 가능하며 float32 반올림 오차 범위의 roundtrip을 확인했다.

## 규모 및 초기 정책 검증

동일 원본 환경에서 난수 행동16,384프레임과 이전 Tanh best의 원래 시작 상태 greedy3,600프레임을 실행하고,4프레임 간격으로4,996개 관측을 수집했다. 이전 모델은 관측 범위를 확인하는 데만 사용했으며 가중치·optimizer·경험을 새 학습으로 전달하지 않는다. 정규화 배율은 위 물리 단위에서 결정했고, 데이터에 fitting하지 않았다.

검사한 정규화 관측의 최대 절댓값은1.712였다. 그룹별 최대는 상대x1.073, 높이1.712, 각도1.552, 속도.955, 점수.827, 시간.999, 목표거리1.012, 플래그1이다. 이것은 검사한 궤적 범위이며 미래 관측을 강제로 이 구간에 제한하지 않는다.

동일 seed2의 같은 초기 ReLU 가중치에서 비교:

| 초기 정책 | raw | normalized |
|---|---:|---:|
| entropy | .008283 | 2.770813 |
| 최대 행동확률 | 99.908% | 7.102% |
| logits 최대-최소 | 37.460 | .203 |

16행동 균등분포 entropy는2.772589다. 수집한 전체 관측에서도 초기 normalized ReLU의 평균 entropy2.771290, 최대 행동확률7.125%였다. 정책이 한 행동에 미리 고정되는 문제는 이 probe에서 해소됐다. 이것이 최종 학습 성공을 보장하지는 않는다.

## 검증과 비교 설정

- raw_v0와 physical_units_v1 각각27,043전이에서 원본 API와 비교를 통과했다. normalized 관측은 원본 관측에 고정 변환을 적용한 결과와 일치했고 보상·종료·점수·시간은 bit exact였다. 세 모드, 실제 timeout, vector API, 자동reset·비활성행을 포함한다.
- 기존 raw 체크포인트 기본값, 손으로 확인한 단위 변환, normalized terminal/reset, 새 ReLU PPO 저장/복원/평가와 기존 plasticity/fast checkpoint까지16개 테스트를 통과했다.
- 이전 LYiHub 실험 대비 learner35개 필드 중 `model:lyihub_tanh→mlp`만 변경한다. 입력68, 너비512×512, LayerNormfalse, seed2, AdamW1e-4, gamma.99, lambda.95,128환경×32step,32minibatch×2epoch,29999104물리프레임 예산은 같다.
- 환경 설정은 `policy_encoding:raw_v0→physical_units_v1`만 변경했다. physics/task와 원본68차원 정보는 유지한다.
- seed2 초기 파라미터 SHA256은 이전 Tanh 실행과 같은 `e34ef8f54b62b59fcd156e76262a73df506b2036e56fe5794f45a9f5d4a7fb5a`다. Tanh/ReLU는 학습 파라미터가 없으므로 같은 초기 tensor hash와 다른 활성화가 양립한다. 재사용한 가중치라는 뜻이 아니다.
- preflight 한 update를 실행해 유한값을 검사한 후 폐기한다. seed2로 RNG를 재설정하고 새 agent/optimizer로 본 학습을 시작한다. resume하지 않는다.

검증 증거: `measurements/qwop_lyihub_relu_normalization_20261020/`의 `normalization_probe.json`, `raw_parity.json`, `normalized_parity.json`, `tests.log`. 활성 실행 정보는 준비가 끝난 뒤 아래에 기록한다. 완료 판정은 best/best_fast(있을 때)/final 독립 재평가, study completed와 launcher exit0까지 확인한다.

## 활성 실행

- 권위 manifest: `measurements/qwop_lyihub_relu_normalized_scratch_20261020_203924/manifest.json`
- 출력: `runs/qwop-lyihub/ppo_classic100m_seed2_relu_normalized_scratch_20261020_203924`
- 본 학습 시작:2026-10-20 20:40:41 KST. 시작 당시 launcher167588/pipeline160660이며, 실제 명령행과 WMI job 격리를 확인했다.
- `source/`와 `source_hashes.json`에746개 파일을 동결했다. 원본 DLL/공개task, 정규화 정의, 모델/learner/평가 코드가 포함된다.
- preflight 통과 후 폐기를 확인했다. 최초 본학습 checkpoint4096step의 optimizer step은64회로, preflight의 optimizer 상태가 누적되지 않았다. 초기 모델 hash도 재구성한 fresh seed2 모델과 일치했다.
- preflight의 최대 입력 절댓값1.71372, 초기 entropy2.770813, 최대 행동확률7.102%, 첫 update 이후 entropy2.76664/KL.00586/gradient norm mean.27594로 유한값이었다.
- `startup_audit.json`에서 두 설정 차이, 초기 hash, 동결 파일 hash, optimizer 횟수 및 이전 Tanh best/final 파일 hash 보존을 확인했다. 초기 checkpoint 사본은 `startup_checkpoint.pt`다.
- 30분 보고 자동화는 이 manifest로 갱신해 ACTIVE로 설정했다. ReLU의 effective rank/dormant/sign entropy와 정책·가치 지표를 보고한다. 종료 후 재시작이나 자동 연장은 하지 않는다.

## 완료 결과 (2026-10-20 23:12 확인)

23:05:19 KST에29,999,104프레임을 모두 완료했다. launcher exit0, study completed, 오류 로그0byte, PID 종료를 확인했다. 학습 경과8,674.254초=144.57분, 평균3,458.41frame/s다. 이전 Tanh 실행과 수행 시점·host 부하·궤적이 다르므로 시간 증가를 정규화/ReLU만의 비용으로 해석하지 않는다.

| 독립 greedy 평가 | 최고 checkpoint | 최종 checkpoint |
|---|---:|---:|
| 학습 step |29,081,600|29,999,104|
| 점수/거리 |100.0m|100.0m|
| DLL 완주시간 |**73.166664초**|**74.599998초**|
| frame 수 |2195|2238|
| 성공·종료 |success/terminated true|success/terminated true|
| 시간초과 |false|false|

학습 중 정기 평가에서 처음 확인된 완주는28,262,400step의95.300초였다. 이후28,672,000step80.000초,29,081,600step73.167초가 기록됐다. 전체 TensorBoard 완주시간 기록의 최솟값이 보존된 `best.pt`의 독립 평가와 일치한다. 최종 모델도 별도 원래 시작 상태에서 완주했다. 한 seed와 결정적 greedy episode의 결과이며 일반 성공확률을 의미하지 않는다.

원래 raw/Tanh best82.8m,final81.1m는 모두120초timeout이었다. 이번 normalized/ReLU는 같은 원본 물리·보상과 학습 예산에서 완주 모델을 확보했다. 관측 정규화와 활성화를 동시에 바꿨으므로 어느 변경의 단독 효과인지는 분리하지 않는다.

확률적 학습 중 최대 점수는101.7m, 총10,106episode 중 native 성공390회였다. 이는 계속 변하는 정책의 훈련 통계이며 최종 모델 성공률이 아니다. 최종 entropy.9041, approximate KL.00559, explained variance.8750이고 마지막 plasticity 표본의 effective rank153, dormant1층11.72%/2층51.37%, sign entropy1층.5152/2층.2926이었다.

### best_fast 저장 형식 문제

`best_fast.pt`는 생성되지 않았다. 원본 evaluator가 종료·시간초과 플래그를 `episodes[]` 안에만 제공하는 반면 공통 `fast_finish_time`은 최상위 `terminated`도 요구해 거절했다. 학습·greedy 평가의 완주 여부나 `best.pt` 저장에는 영향을 주지 않았다. 완료된 동결 소스와 checkpoint를 수정하지 않았으며, 현재 확인된 최속 모델은 위 `best.pt`다. 모든 기록된 평가의 최단시간과 해당 checkpoint의 독립평가를 대조했다.

검증된 SHA256:

- best: `0fabb23ede5297e4e29d6060f23b3429d5ba26343baca42e8cf614461d0a2625`
- final: `7a29f322e69be7917e35fe783bb8d033130bdbb73defacab830c86df16551f32`

`best_independent_evaluation.json`, `final_independent_evaluation.json`, group `result_summary.json`의 hash와 실제 파일이 모두 일치했다. 추가 감사는 group의 `completion_audit.json`에 보존했다. 30분 보고 자동화는 PAUSED로 변경했다. 추가 학습·resume·설정 변경은 하지 않았다.
