# LYiHub 선형 속도 보상 비교 실험

2026-10-21 사용자가 이전 선형 속도 식으로 비교 실험을 요청했다. 원본 `envs/qwop/reward.js`의 `qwopRunMove`가 사용하는 식을 확인한 뒤, 완료된 LYiHub 제곱 보상 실험에서 **속도 보상 곡선 하나만** 변경했다. 물리나 learner를 동시에 바꾸지 않는다.

## 실제 보상과 비교 범위

`x_t=100+(raw[25]-raw[63])/10`, `v_t=30*(x_t-x_(t-1))`,

`u_t=clip((1-sin(torso_angle_t))/1.9,0,1)`, `q_t=clip(v_t/V,0,1)`.

- 이전: `r_t = u_t*q_t^2`.
- 이번: **`r_t = u_t*(1+5*q_t)/6`**, **V=3.0m/s**.
- 높이와 control 항은 모두1. 속도는 질량가중 COM이나 원본 반올림 score가 아닌 연속 torso 위치 차분이다.
- 정지/후퇴에서도 속도 항은1/6,1.5m/s에서는7/12,3m/s 이상에서는1이다. 몸통 수직성 항은 여전히 곱한다.
- 사용자가 쓴 `(1+5v)/6V`를 전체 분모 `6V`로 해석한 것이 아니라, 원래 코드의 **속도 비율을 먼저 정규화한 `(1+5*clip(v/V,0,1))/6`**를 사용한다. 시작 전 이 해석을 설명했다.
- 과거 원본 run task의 기본 V가 `100/45.530`인 것까지 되돌리지는 않았다. 이번에는 직전 제곱 비교군의 **V=3.0을 그대로** 유지하므로 reward 곡선 효과를 분리한다.

기존 고정 LYiHub DLL commit `a8b29747c03e297f115975f60b8ba11157a1634f`와 public C++ 물리는 그대로다. 관측68 `physical_units_v1`, action16 마스크, 원본 실패/착지 flags,7500frame=명목250초, native120초 truncation 무시, 자체 cap zero bootstrap(`timeout_bootstrap=False`)도 같다. native 진행 보상/완주 bonus/실패-10은 추가하지 않는다.

이전 완료 run:
`runs/qwop-lyihub/ppo_displacement_v3_seed2_scratch_20261021_004752`.

비교 기준은 best_fast **57.166668초/100.3m**, best **57.700001초/101.2m**, final **62.1m 실패**다. reward 척도가 달라 raw return을 서로 비교하지 않는다. 선형식의 정지 보상으로 return-best가 정지 또는 장기 생존을 선택할 수 있으므로 **best와 best_fast와 final을 분리**해서 판단한다. 이 변경이 더 빠른 주행을 보장하지 않는다.

## 모델·학습 설정

```text
68 fixed normalized observations
  → Linear512 → ReLU → Linear512 → ReLU
       ├─ policy16
       └─ value1
```

총306,705parameters, LayerNorm없음. 직전 제곱 run과 learner35개 필드가 모두 동일하다.

- PPO shared MLP, AdamW lr1e-4/eps1e-8/weight_decay0.
- 128환경×32step=4096batch,32minibatch×2epoch, gamma.99, GAE lambda.95.
- clip.2, value coefficient.5, entropy coefficient.01, max_grad_norm10.
- advantage normalization/clip value loss 적용, lr annealing/SIGReg 미사용.
- 총29,999,104물리frame. seed2로 새 모델/optimizer를 만들어 from scratch, resume없음.
- 초기 tensor hash는 `e34ef8f54b62b59fcd156e76262a73df506b2036e56fe5794f45a9f5d4a7fb5a`. 동일 seed 재생성의 결과이며 이전 학습된 가중치를 불러온 것이 아니다.
- 초기 entropy2.770813/최대 행동확률7.102%. preflight4096frame의 update를 통과한 뒤 폐기하고 재시드해 본학습을 시작한다.

## 검증

`measurements/qwop_lyihub_linear_validation_20261021/validation.json`:

- 원본 DLL/public task30개 파일 hash 불변.
- 독립 public DLL handle과 **16,287물리frame** 대조. 모든16고정행동/교대/난수/실제7500frame timeout/원래 native73.167초 tape/직전 best_fast57.167초 tape 포함.
- float32 카메라 상대 좌표 복원 오차 범위 안에서 위치·속도·독립 선형 보상 일치. 원본 실패/착지/시간/점수와 자체 유한 cap 확인.
- 관련 displacement/native task contract **16테스트** 통과. 이후 새 선형 모드의 작은 PPO 학습→체크포인트 저장→설정 복원→동일 greedy 재생까지 포함한 displacement7테스트도 통과했다(`tests.log`). 제곱 경로 회귀도 유지한다.
- 선형 task 설정/체크포인트, 후퇴·정지 baseline, 상한 clip, inverted upright, TensorEnv finite cap/final_obs, 자동 reset 속도 재초기화를 확인했다.

## 실행 및 보존

- manifest: `measurements/qwop_lyihub_displacement_linear_scratch_20261021_112323/manifest.json`.
- output: `runs/qwop-lyihub/ppo_displacement_linear_v3_seed2_scratch_20261021_112323`.
- source: group `source/`,748개 소스·리소스 hash 고정.
- WMI launcher PID375112, pipeline PID371132는 시작 당시 값이다. 실제 PID/명령행/생성 시각과 `outside_inherited_job=true`를 함께 확인한다.
- 본학습 시작 **2026-10-21 11:24:13 KST**. 초기 preflight는 passed/discarded이고 pipeline stderr는 비어 있다.
- `startup_audit.json`에서 동일35개 learner 필드, env reward_mode 단독 차이, 초기 모델 hash, preflight 폐기, optimizer step 누적, 기존 best/best_fast/final hash 보존 및 소스 hash를 검사한다.
- 11:26:16 KST startup audit **passed**:748개 소스 hash,409600step/100update/6400optimizer step, 이전3개 체크포인트 hash 보존 확인. 첫409600step greedy 평가는0.7m/250초 timeout이며 아직 완주 모델은 없다. 초기 결과를 실험의 최종 결론으로 해석하지 않는다.

기존 `qwop-flash-30` heartbeat를 이 manifest 대상으로 ACTIVE 갱신해30분마다 짧은 한국어 보고를 이어간다. 완료 시 best/best_fast(있으면)/final 독립 평가와 hash, launcher exit0/study completed/result_summary를 확인하고 PAUSED한다. 한 seed/여러 체크포인트 평가를 일반 성공확률로 해석하지 않는다. 자동 추가 학습/재시작/resume은 없다.

재현 도구: `experiments/qwop_lyihub/displacement.py --validate --curve linear`, `--prepare --curve linear`. 검증 이후 새 실험 전용 source snapshot과 manifest를 만든다. 과거 완료 run/동결 소스/영상/분석 자료는 보존한다.
