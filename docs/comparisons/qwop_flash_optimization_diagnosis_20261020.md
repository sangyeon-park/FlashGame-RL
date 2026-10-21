# 수정된 Flash PPO와 HTML5 PPO의 학습 격차 진단

대상은 입력 캐시를 고친 `html5_motor_scale_v1` Flash 실행이다. 이전 `raw_v0` 입력 붕괴 실행과 구분한다. 두 실행은 동일한 seed 2, 초기 가중치, 512×512 공유 MLP, PPO/보상 설정, 29,999,104 물리 프레임을 사용했다. 환경 동역학은 다르다. 동일 seed가 동일 경험을 보장하지 않는다.

- HTML5: `runs/qwop/ppo_speed_20261016_retry_square0_s2_seed2`
- Flash: `runs/qwop-flash/ppo_html5_record_seed2_direct_scratch_20261020_112241`
- 이번 조사에서는 학습/optimizer.step/재개/설정 변경을 하지 않았다.

## 결론

현재 기록에서 가장 잘 지지되는 설명은 **Flash 동역학에서 좋은 보행을 발견하고 개선하는 표본 효율이 낮았고, 같은 학습 예산에서 더 느린 보행에 머물렀다**는 것이다. 입력 폭주, 정책 업데이트 폭발, critic 붕괴를 현재 차이의 원인으로 볼 근거는 없다. 후반의 더 높은 dormant 비율은 보조적인 의심 지표지만 원인이라는 증거는 아니다. 한 실행씩이므로 물리적 속도 상한과 특정 seed의 학습 경로를 분리할 수 없다.

## 차이는 초반부터 존재

전체 TensorBoard scalar를 읽고 Flash pipeline의 반복된 `Latest eval`을 global step으로 중복 제거했다. 정기 greedy 평가는 409,600 프레임 간격이며 최종 평가도 포함한다. 각 시점의 모델은 다르므로 아래 완주 개수는 고정 정책의 성공 확률이 아니다.

| 지표 | HTML5 | 수정 Flash |
|---|---:|---:|
| 최초 관측된 greedy 완주 시점 | 3,686,400 | 4,505,600 |
| 500만~1,000만 프레임: 완주한 체크포인트/평가 수 | 11/12 | 6/12 |
| 같은 구간 완주 시간 중앙값 | 50.20초 | 60.07초 |
| 1,000만~2,000만: 완주 체크포인트/평가 수 | 21/24 | 13/24 |
| 같은 구간 완주 시간 중앙값 | 46.23초 | 56.93초 |
| 2,000만~3,000만: 완주 체크포인트/평가 수 | 25/26 | 22/26 |
| 같은 구간 완주 시간 중앙값 | 45.00초 | 53.83초 |
| best_fast 독립 재현 | 41.20초 | 51.13초 |

첫 100만 프레임에서 기록된 episode return 중앙값은 HTML5 1.6664, Flash 0.3337이다. episode 단위 통계여서 길이에 따른 표본 구성 차이가 있다. 이때 explained variance 중앙값은 0.8315 대 -0.0213이며 value loss는 0.1027 대 0.000740이다. Flash의 초반 예측 대상/보상 신호 자체가 작았으므로 이 음의 EV를 단독으로 critic 폭주라고 해석하면 안 된다. 이 초기 지연은 후반 dormant 격차가 생기기 전부터 존재한다.

## PPO가 망가졌다는 지표는 없다

마지막 100번 업데이트 중앙값이며 마지막 한 점의 우연성을 줄였다.

| 지표 | HTML5 | 수정 Flash | 해석 |
|---|---:|---:|---|
| approximate KL | 0.01598 | 0.01211 | Flash 업데이트 폭발 근거 없음 |
| clip fraction | 0.13824 | 0.12561 | Flash만 과도하게 clipping되지 않음 |
| explained variance | 0.97466 | 0.96291 | 두 critic 모두 자신의 rollout target을 잘 설명 |
| policy entropy | 0.75448 | 0.82046 | Flash가 먼저 결정론적으로 굳었다는 설명과 불일치 |
| rollout terminal coverage | 0.01050 | 0.01062 | 후반 종료 신호 도달 비율도 비슷 |

최근 100개 plasticity 측정 중앙값(약 410만 프레임):

- effective rank: HTML5 214, Flash 212. 측정 표본은 최신 on-policy 관측 256개이며 이론적 표본 상한은 256이다.
- 두 번째 ReLU의 dormant 비율: HTML5 23.83%, Flash 32.42%.
- 같은 층 sign entropy: HTML5 0.46465, Flash 0.40186.

Flash에서 일부 유닛이 덜 쓰이는 현상은 크다. 하지만 rank는 비슷하고 완전 붕괴가 없으며, 방문 상태 분포 자체가 다르므로 **표현 학습 여유 감소의 후보/결과**이지 원인 확정이 아니다. 0-threshold dormant 정의여서 '전역적으로 죽은 유닛'이 아니라 해당 256개 표본에서 활성화되지 않은 유닛이다.

## 새 on-policy gradient 조사

각 환경의 best_fast와 final, checkpoint마다 샘플링 seed 10101/10102/10103을 사용했다. 32개 환경에서 저장 정책으로 512 프레임 warmup 후 32 프레임을 수집했다. 1,024개 최신 관측 중 256개를 별도 RNG로 추출해 plasticity/공유 trunk gradient를 측정했다. 추가로 실제 학습과 같은 128개 minibatch를 8개로 나누어 첫 업데이트 전 gradient를 계산했다. optimizer.step은 0번이며 가중치 hash는 전후 동일하다.

128개 minibatch 통계의 각 rollout 중앙값, 아래 범위는 3개 rollout에 걸친 범위다.

| checkpoint | value/policy 공유 gradient norm 비 | policy-value cosine | entropy/policy gradient norm 비 |
|---|---:|---:|---:|
| HTML5 best_fast | 2.97~8.98 | -0.012~0.097 | 1.04~1.48% |
| Flash best_fast | 2.42~12.49 | 0.016~0.175 | 1.04~1.15% |
| HTML5 final | 3.92~8.04 | 0.022~0.080 | 0.90~1.39% |
| Flash final | 2.35~5.03 | -0.092~0.035 | 0.78~1.16% |

value gradient는 vf_coef=0.5, entropy gradient는 ent_coef=0.01을 적용한 값이다. 두 환경 모두 value gradient가 policy보다 크며 norm clipping도 나타난다. Flash만 지속적으로 더 큰 critic 간섭/정책과 반대 방향의 gradient를 보이지 않았다. entropy gradient도 정책보다 약 1%이므로, 관측된 높은 entropy만으로 'entropy 보너스가 속도 학습을 막았다'고 결론 내릴 근거는 약하다. 이 조사는 고정 checkpoint의 제한된 새 rollout이며 학습 전 과정의 인과 검증은 아니다. HTML5에는 과거 grad_norm 로그가 없어 Flash의 과거 grad_norm과 역사적 직접 비교는 불가능하다.

## 가장 유력한 원인과 남은 불확실성

1. **동역학 변화에 따른 탐색/보행 최적화 난도**. Flash는 physics 후 controller, HTML5는 controller 후 physics여서 입력 반영이 1프레임 다르다. 머리 안정화 계수도 400 대 4다. 같은 탐색 분포와 하이퍼파라미터가 같은 유효 보행 경험을 주지 않는다. 실제 학습 격차는 초반부터 나타나고 후반까지 유지된다. 다만 어떤 차이가 몇 초를 설명하는지는 현재 로그로 식별되지 않는다.
2. **더 느린 보행 주변에서 개선하는 학습 경로**. best_fast 영상의 시간 차이 중 약 83%는 허들 밖 두 평지 구간에서 발생한다. 자세/제어 보상은 거의 같고 속도 항이 낮다. 보상 목표 3m/s에 도달한 프레임 비율은 둘 다 0%여서 속도 항의 상한 포화가 학습을 막은 것은 아니다. 느린 상태가 더 보상받은 결과라고 볼 근거도 없다.
3. **후반 표현 여유 감소 가능성**. Flash의 dormant 비율이 높다. 원인인지 느린 보행의 좁은 상태 분포가 만든 결과인지는 추가 대조 실험이 필요하다.

두 실행은 gamma=.99, lambda=.95, rollout=32다. 할인 유효 길이는 약 100프레임, GAE 계수 gamma*lambda=.9405의 e-fold 길이는 약 16.3프레임이다. 이는 credit assignment를 짧게 만드는 공통 설정이며, Flash가 입력 지연/접촉 전환 때문에 더 민감할 가능성은 있다. HTML5도 같은 설정으로 성공했으므로 이것만을 원인으로 단정할 수 없다.

원본 자동 ENTER_FRAME 검증에서는 Flash best_fast가 1,534프레임, 51.13초로 재현됐고 매 프레임의 관측이 direct 환경과 일치했다. 따라서 검증한 궤적에서 direct 환경만 더 느리게 실행된 문제는 아니다. 검증 런타임은 Ruffle이며 Adobe Flash Player까지 검증한 것은 아니다.

원인을 분리하는 다음 학습 실험은 원본 물리를 유지한 **동일 설정의 독립 seed 반복**이 우선이다. 이후에만 rollout/GAE 또는 관측·네트워크 변경을 하나씩 비교하는 것이 타당하다. 이번 요청에서는 추가 학습을 시작하지 않았다.

## 재현 산출물

`measurements/qwop_optimization_diagnosis_20261020/`의 `analyze.py`, `summarize.py`, `fresh.py`, `plot.py`와 결과 `historical.json`, `evaluation_progress.json`, `fresh.json`, `scalars.csv`, `optimization_comparison.png`를 보존했다. 정기 Flash 평가는 pipeline의 소수 둘째 자리 문자열에서 읽으므로 표의 해당 중앙값도 그 정밀도를 따른다. best_fast 독립 재현 시간은 원시 프레임 수 기준이다.
