# QWOP-LYiHub 별도 환경 및 fresh PPO 실험

2026-10-20 사용자의 요청에 따라 `qwop`, `qwop-flash`와 구별되는 `qwop-lyihub`를 등록했다. [환경 설명](../mdp/qwop_lyihub.md)의 원본 DLL/공개 task를 그대로 사용하고, 동일성 검증 후 새 모델·optimizer로 시작했다. 기존 학습은 이어받지 않았다.

## 동일성 근거

- 원본 저장소 commit `a8b29747c03e297f115975f60b8ba11157a1634f`와 배포 DLL을 고정했다. 원본 파일 30개 hash를 보존했다.
- 공개 C++ 원본을 수정 없이 빌드했다. 동일 DLL을 원본 scalar API, 원본 native vector API, 새 tensor 어댑터에서 사용했다.
- 세 모드와 timeout/reset을 포함한 **27,043 전이 프레임**에서 관측·보상·종료·점수·시간이 일치했다. 독립 C++ 물리 재구현과 비교한 것이 아니라 원본 API에 대한 어댑터 보존 검사다.
- 환경 등록/설정/종료 관측/작은 PPO 학습/저장/재평가 테스트 3개 통과, plasticity 및 fastest checkpoint 기존 회귀 검사 11개 통과.
- 결과: `measurements/qwop_lyihub_build_20261020/parity.json`, 활성 group의 `parity_gate.json`, `startup_audit.json`.

## 학습 설정과 비교 제한

| 항목 | 설정 |
|---|---|
| 환경 | 원본 `classic_100m`, 원본 보상, 원본 120초 timeout |
| 입력/행동 | 원본 68차원 / QWOP 16조합 |
| 모델 | 공유 `68→512 Tanh→512 Tanh`, policy16/value1, 306,705 parameters |
| 초기화 | seed2, 새 모델·optimizer, resume 없음, preflight 가중치 폐기 |
| 초기 모델 SHA256 | `e34ef8f54b62b59fcd156e76262a73df506b2036e56fe5794f45a9f5d4a7fb5a` |
| 예산 | 29,999,104 물리 step |
| optimizer | AdamW, lr=0.0001, eps=1e-8, weight_decay=0 |
| rollout/update | 128환경×32step, 32 minibatch×2 epoch, gamma=.99, GAE lambda=.95 |
| PPO | clip=.2, entropy coef=.01, value coef=.5, max_grad_norm=10, LayerNorm 없음 |
| 평가 | 409,600step 간격 greedy, best는 return 기준, best_fast는 성공 완주시간 기준 |

앞선 HTML5/Flash 실험의 learner 35개 필드 중 33개가 같다. `observation_dim=68`과 `model=lyihub_tanh`는 달라졌다. **원본 저장소의 PPO 기본 설정 전체를 복제한 실험은 아니다.** 원본은 기본 너비128×128, 본 실험은 기존 비교 설정의 너비512×512를 유지한다. 원본 ActorCritic을 512×512로 생성한 결과와 초기 가중치·출력이 일치함을 확인했다.

Tanh를 선택한 이유는 원본 68차원 관측의 초기 목적지 거리 입력이 약497/997이기 때문이다. 기존 ReLU 모델을 그대로 적용한 초기 probe는 entropy .00828, 최대 행동확률99.908%였다. 같은 가중치의 Tanh는 entropy2.75003, 최대 행동확률8.36%였다. 관측을 바꾸지 않으면서 원본 저장소와 같은 활성화를 사용했다. ReLU로 준비했던 `183844` group은 학습을 실행하지 않은 준비본이다.

모델 진단은 entropy/KL/explained variance/effective rank와 `plasticity/tanh_saturation_ratio_layer_1`, `_layer_2`를 본다. 기존 ReLU의 dormant 비율을 Tanh의 죽은 뉴런 비율로 해석하지 않는다. 서로 다른 환경·보상의 raw return 및 완주시간은 동일 MDP 성능처럼 직접 비교하지 않는다.

## 활성 실행

- 권위 manifest: `measurements/qwop_lyihub_scratch_20261020_184211/manifest.json`
- 결과 폴더: `runs/qwop-lyihub/ppo_classic100m_seed2_scratch_20261020_184211`
- 동결 소스: 위 group의 `source/`, `source_hashes.json`
- 시작: 2026-10-20 18:43:06 KST, launcher136368 / pipeline138700 (PID는 시작 당시 값)
- 사전 4,096step 업데이트는 통과 후 폐기했다. RNG를 seed2로 재설정하고 새 agent/optimizer를 만들어 본 학습을 시작했다.
- WMI supervisor가 상속된 도구 job 밖에서 실행됨을 `launcher_ownership.json`으로 확인했다.
- 완료 판정은 `study_status=completed`, launcher exit0, `result_summary.json`, best/best_fast(존재할 때)/final 독립 평가까지 확인한다. 단일 greedy episode를 일반 성공확률로 해석하지 않는다.

진행 수치와 ETA는 변하므로 `status.json`과 실제 PID/명령행을 함께 확인한다. 완료 후 자동 추가 학습·resume은 하지 않는다.

시작 감사에서는 동결 소스744개 hash와 optimizer 누적25,600회/400update/1,638,400step의 대응을 확인했다. 2,129,920step의 초기 진단은 entropy2.2944, approximate KL.00954, explained variance.6254, effective rank26이었다. Tanh 포화 비율(`abs(output)>=.99`)은 1층98.23%, 2층54.12%로 높다. 이를 정상 입력 표현이라고 단정하지 않으며, 원본 관측·모델 설정을 유지한 이번 실험에서 추적한다. 이 시점 greedy 최고는1.3m, 확률적 학습 점수 최대는40.5m로 완주 모델은 아직 없다. 이 수치는 시작 시점 기록이며 최종 결과가 아니다.

복구 도구는 GitHub archive의 LF를 기록된 Windows checkout의 CRLF로 복원한 뒤 hash를 검증한다. 별도 archive 재다운로드 검사에서30개 원본 파일이 모두 일치했다. 이 복구 도구 보완은 실행 중인 동결 환경·학습 설정을 변경하지 않는다.

## 완료 결과 (2026-10-20 20:18 확인)

20:11:30 KST에29,999,104step을 모두 마쳤다. `study_status=completed`, launcher exit0을 확인했고 두 PID는 종료됐다. 오류 로그는 비어 있다. 실제 학습 경과5,299.699초=88.33분, 평균5,660.53frame/s다.

독립 greedy 재평가에서 `best.pt`(28,672,000step)는82.8m, `final.pt`는81.1m였다. 둘 다 원본120초 제한에서 truncated이며 성공 완주가 아니다. `best_fast.pt`는 생성되지 않았다. 학습 중 확률적 행동의 최대 점수는85.6m이며 평가 기록과 구분한다. 종료 시 학습 통계는12,182episodes, 성공0회다. 이것을 일반 성공확률 추정으로 사용하지 않는다.

독립평가 파일과 `result_summary.json`의 checkpoint SHA256을 실제 파일과 대조해 일치함을 확인했다.

- best: `5bcfc3e0e1ff59cb9a5d90be207d5bcaafe9aca06544b9169c845e11d2368082`
- final: `e2cfd8117ee03c858c94f12f66f185b371afc7c11f79e8c961f2ca9a06484d17`

최종 entropy1.3468, approximate KL.00784, explained variance.99955다. 마지막 plasticity 표본(29,982,720step)의 effective rank52, Tanh 포화 비율1층98.43%/2층90.21%다. 높은 포화는 관찰된 문제 후보이나 이 측정만으로 미완주의 단일 원인이라고 결론내리지 않는다. 정기 보고 자동화를 PAUSED했고 추가 학습·resume·설정 변경은 하지 않았다.
