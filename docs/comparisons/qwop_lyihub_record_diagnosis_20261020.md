# QWOP-LYiHub normalized/ReLU 기록이 기존 HTML5·Flash보다 느린 이유

2026-10-20. 완료된 실험·checkpoint·설정은 수정하지 않았다. 새 원래 시작 상태 greedy 재생, 기존 검증된 원래 시작 상태 궤적, 전체 TensorBoard 기록, 원본/로컬 학습 소스를 대조했다. 추가 학습이나 resume은 없다. 여기서 기존 버전은 로컬 HTML5/원본 Flash 비교 실험을 뜻하며, 이전 raw/Tanh LYiHub보다 normalized/ReLU는 미완주→완주로 개선됐다.

가장 직접적인 관찰은 **평지에서 지속적으로 느린 보행 정책**, **완주 발견이 늦어 속도 개선 학습 기간이 매우 짧음**, **보상·할인 구조 차이**다. 별도로 원본 LYiHub 학습기와 공통 PPO의 **timeout bootstrap 처리 불일치**를 확인했다. 물리의 최고속도 한계가 낮다거나 특정 원인이 몇 초를 만들었다는 인과 분해는 하지 못했다.

## 비교 대상

| 항목 | HTML5 | Flash V3 | LYiHub normalized/ReLU |
|---|---:|---:|---:|
| 최고 원래 시작 greedy 완주 |41.200초|51.133초|73.167초|
| 학습 프레임 |29,999,104|29,999,104|29,999,104|
| 최초 기록된 greedy 완주 step |3,686,400|4,505,600|28,262,400|
| 첫 greedy 완주 이후 남은 예산 |26,312,704|25,493,504|1,736,704|
| 마지막 학습 rollout effective rank |214|206|153|
| 마지막 학습 rollout layer2 dormant |22.85%|32.62%|51.37%|
| 마지막 학습 entropy |.7745|.7836|.9041|
| 마지막 approximate KL |.01490|.01262|.00559|
| 마지막 explained variance |.9599|.9855|.8750|

모두 seed2/PPO128환경×32step/32minibatch×2epoch/AdamW1e-4/512×512 ReLU/LayerNormfalse다. LYiHub는 입력68, 다른 두 환경은253으로 초기 모델 tensor와 입력 정보가 같지는 않다. 물리·보상·시간 제한·timeout 계약도 다르다. raw return이나 value loss 크기를 환경 간 직접 비교해 우열을 정하지 않는다. 단일 seed나 훈련 중 변화하는 정책의 episode 통계를 최종 성공확률로 해석하지 않는다.

## 1. 직접 원인: 허들 대기가 아닌 평지 속도

LYiHub `best.pt`를 새 원래 시작 상태에서 재생해2195프레임/원본 DLL 시간73.166664초 완주를 재현했다. HTML5/Flash는 앞서 검증된 원래 시작 상태 raw trajectory를 읽었다. 거리 기준은 동일하게 **torso 위치**로 계산했다. DLL의 score는0.1m 양자화돼 있으므로 구간 경계에는 사용하지 않았다. LYiHub 관측의 모래 구간 상대 거리와 몸통의 카메라 상대 x에서 절대 torso 위치를 복원했다.

| 구간 시간 | HTML5 | Flash | LYiHub |
|---|---:|---:|---:|
| 시작–10m |6.867초|6.900초|8.433초|
| 10–45m |13.133초|17.467초|23.467초|
| 45–55m 허들 부근 |3.933초|4.933초|6.833초|
| 55–95m |15.200초|19.100초|30.733초|
| 95m–착지 완료 |2.067초|2.733초|3.700초|

Flash 대비22.033초 차이 중 평지10–45m/55–95m가17.633초, **80.03%**를 차지한다. HTML5 대비31.967초 차이도 같은 평지가25.867초,80.92%다. 구간은 단순 고정 거리 창이며 허들의 모든 동역학 영향을 격리한 구간이라는 뜻은 아니다.

몸통 평균 속도는 HTML52.441m/s, Flash1.969m/s, LYiHub1.369m/s였다. 머리 평균 높이는1.384/1.405/1.562m, torso upright alignment 평균은.931/.982/.959다. LYiHub가 유난히 낮게 엎드리거나 장시간 멈춰서만 느려진 모습은 아니다. 행동 변경 빈도도14.20/12.71/7.75회/초로 달랐지만 행동 전환이 적은 것이 느린 속도의 원인이라는 뜻은 아니다. 빠른 gait로 단순히 행동 빈도만 늘리는 실험은 하지 않았다.

DLL 신체 질량은 공개되지 않아 LYiHub의 질량가중 COM 속도를 임의로 계산하지 않았다. 이번 표는 일관되게 torso 속도이며 과거 COM 표의 숫자와 섞지 않는다. 모든 기록의 경기 시계는 명목30Hz, 물리dt는.04로 환산 오류를 원인으로 삼을 근거가 없다.

## 2. 보상과 할인 구조: 빠른 보행 학습 신호가 다름

HTML5/Flash는 매 프레임 `height × upright × control × clip(vCOM/3,0,1)^2`를 받는다. LYiHub 원본 classic 보상은 최고 전진 점수 증가분과 완주 시`120-time`, 실패/timeout -10이다. 이 실험에서 원본 task 동일성을 유지하려고 보상은 바꾸지 않았다.

- LYiHub 최고 궤적의 **54.67% 프레임 보상이0**이다. HTML5/Flash는 각각.40%/.65%다. LYiHub 진행 점수는0.1m 단위이며 같은 최고 전진 점수 범위에서 뒤로 갔다 돌아오는 동안 보상을 다시 주지 않는다. 매 프레임 속도의 연속적인 차이를 같은 방식으로 평가하지 않는다.
- LYiHub에도 빠른 완주 인센티브는 존재한다. 같은 진행 점수100을 가정한 단순 보상 계산은73.167초146.533점,51.133초168.567점이다. 이를 실제로 그 시간에 달릴 수 있다는 물리 증거로 사용하지 않는다.
- 그러나 gamma=.99는1프레임마다 적용된다.10초 뒤의 보상 가중치는`.99^300=.0490`,20초 뒤는`.002405`다.
- 실제73.167초 tape에서46.833점의 완주 보너스는 출발 시점 할인 기여가약`1.24e-8`이다. 50m 시점에도 약`.000521`이고,90m에서야약4.736이다. 초반에는 멀리 있는 완주시간 항보다 가까운 진행 보상이 주로 작용한다.
- gamma와lambda의 곱`.9405`의 GAE 직접 잔차 가중치는1초 후.1588,3초 후.0040이다. rollout32프레임은명목1.067초다. 이것이 장기 학습을 불가능하게 한다는 뜻은 아니다. critic을 통한 bootstrapping이 장기 보상을 전달할 수 있으나 그 전달이 잘 학습돼야 한다.

따라서 원본 속도 제곱 보상에서 잘 작동한 같은 gamma/rollout 설정이, 느린 초기 정책·120초 제한·마지막 시간 보너스 task에도 같은 효율로 작동한다고 가정할 수 없다. 보상이 다르다는 사실과 할인 산술은 확정적이나, 보상만 바꾼 통제 실험 없이 기록 차이의 비율을 부여할 수는 없다.

## 3. 완료 예산의 대부분을 완주 발견에 사용

LYiHub 최초 학습 episode return이 비완주 상한90을 넘은 step도28,217,600이었다. 기록된 greedy 첫 완주28,262,400과 가깝다. 단순히 평가 간격 때문에 초반 완주를 놓쳤다는 설명만으로는 부족하다.

첫 greedy 완주가 전체 예산의94.21% 지점이라 남은 예산은1,736,704프레임,5.79%였다. HTML5/Flash는 각각3.686M/4.506M에서 완주를 기록하고25M 이상을 더 학습했다. 완주 후 속도 개선에 쓸 수 있었던 물리 프레임이 약15배 차이 난다.

새 환경의 완주 기록은28.262M에서95.300초→28.672M에서80.000초→29.082M에서73.167초로 개선됐다. 최종은74.600초다. 예산 말미에 새로운 완주 gait를 찾았으며 고속 주행까지 충분히 수렴한 것으로 볼 근거는 약하다. 이것이 더 학습하면41초/51초에 도달한다는 보장은 아니며 자동 추가 학습은 하지 않았다.

## 4. 신경망 입력 폭주·완전 붕괴는 현재 주된 설명이 아님

완주 궤적 전체 normalized 입력의 최대 절댓값은1.9465였다. 원래 ReLU probe의497/997 목적지 거리로 logits가37.46 벌어지고 한 행동확률99.91%가 되던 문제는 재현되지 않았다.

동결된 최고 정책을 최근 수집한 greedy 궤적에서 검사한 평균 entropy는 HTML5.765/Flash.915/LYiHub1.033, 평균 최대행동확률은.712/.648/.585였다. LYiHub는 상태별 확률 변화도 있으며 action16조합 중여러 개를 사용한다. 한 행동·한 확률분포로 완전히 붕괴한 상태는 아니다.

다만 마지막 훈련 표본에서 LYiHub layer2 dormant51.37%는 다른 두 실행보다 높고 effective rank153은214/206보다 낮다. 원래 시작 greedy256상태의 독립 진단도 rank150대201/208, dormant51.37%대28.52%/35.94%였다. 표본·정책·관측 분포가 달라 이 수치만으로 인과를 주장하지 않는다. 부분적인 표현 제한은 후보지만 이미 성공 정책인 다른 실행도 dormant 뉴런이 있고, rank가0인 과거 입력 붕괴와는 다르다.

PPO approximate KL>.1인 update 비율은세 실행 모두0이었다. 새 실행의 마지막1M프레임 KL 평균은.00686, entropy평균.955였다. 업데이트 폭주나 무작위 탐색 완전 소실이 현재 주행 저하의 가장 직접적인 증거는 아니다. 높은 explained variance도 주어진 value target에 대한 적합도이지 빠른 정책임을 의미하지 않는다. 서로 다른 reward scale의 value loss 원값은 직접 우열 비교하지 않았다.

## 5. 새로 확인한 원본 학습기와의 timeout 처리 불일치

환경 DLL·원본 task·원시 관측·reward/flags를 같은 행동에서 대조한 검증은 통과했다. 하지만 **우리 공통 PPO learner의 timeout target은 원본 LYiHub PPO와 같지 않았다.** 이 차이는 앞선 결과 보고에서 빠졌다. 환경 동일성만으로 학습 알고리즘의 동일성을 주장할 수 없다.

- 원본 `vendor/scripts/train_ppo.py`421행은`done=terminated|truncated`,290행은`next_nonterminal=1-done`로 timeout에서미래가치를0으로 만든다.
- 우리 `algorithms/ppo.py`146–148행은truncated에서`V(final_obs)`를 쓰고terminated에서만0으로 만든다.
- 따라서 마지막 보상이-10인 동일한 native timeout 상태에서 원본의 value target은-10, 로컬은`-10+.99V(final_obs)`다. 다음 episode의 reset 관측을 잘못 읽은 문제는 아니며, 정확한 final_obs를 써도 유한 episode 종료를 처리하는 의미가 달라지는 문제다.

이 task의120초는 명시적 실패 패널티와 시간이 관측에 포함된 유한 제한이다. 원본 episode objective를 재현하려면 learner에서 이 timeout의 zero bootstrap 의미도 맞추는 것이 타당하다. 단순한 외부 시간 제한을 가진 continuing task의 일반 Gym truncation과 구별해야 한다.

실측 예시: 이전 raw/Tanh best를 새 원래 시작에서 재생하면82.8m/120초 timeout에서`V(final)=-95.705`였다. 원본 타깃-10에 비해 로컬 타깃은-104.748이다. 실제 직전 V도-95.730이었다. 이 수치는 반복적인 미래 timeout 패널티를 암묵적으로 더하는 문제와 일관되지만, 그 하나만으로 모든 Tanh 실패를 설명하지는 않는다.

새 normalized/ReLU best도 **동일한 유효 native timeout 상태**에 질의하면V=-5.95955, 타깃은-15.89995대원본-10이다. 이 상태는 이전 Tanh 정책이 만든 상태다. 새 ReLU의 과거 학습 중 실제로 어떤 timeout target을 가졌는지 복원한 것은 아니며, 이 후보가73.167초에 끼친 인과효과를 측정한 것도 아니다. 완주한 현재 ReLU trajectory의 마지막은terminated이므로 그 완주 자체의 terminal target은 정상적으로0 bootstrap이다.

현재 source/frozen run/체크포인트는 수정하지 않았다. 먼저 이 learner 계약 차이를 맞춘 별도 통제 실험으로 영향도를 확인하는 것이 우선이며, 그 다음 원본 reward를 유지한 discount/rollout 비교나 별도 speed task 비교로 요인을 분리할 수 있다.

## 물리 및 관측 차이에 대한 한계

LYiHub DLL은 Flash와 같은 시스템으로 검증된 것이 아니다. 앞선 동일 행동열 검사에서 Flash 최고1534프레임 tape는 DLL에서257프레임에 실패했다. DLL의 키 적용 위상도 다르다. 새 모델은68개 신체·시각·코스 관측을 사용하며 HTML5/Flash253개에는 관절 모터/토크/각속도/접촉 정보 등이 더 있다. 정보 표현과 제어 난이도가 달라진다. 다만 관측 차이만의 성능 저하나 DLL의 최고속도 한계를 이번 실험으로 산출할 수 없다. 물리·관측·보상·learner 계약·seed를 함께 고려해야 한다.

## 재현 자료

`measurements/qwop_lyihub_record_diagnosis_20261020/`:

- `training_metrics.py/json`:전체TB기록의 구간 통계, 최초 완주, 최종/마지막1M진단.
- `trajectories.py/json`, `lyihub_best_trajectory.npz`:새 원래 시작 replay와 구간/자세/정책 통계. 종전 HTML5/Flash trace provenance와checkpoint hash포함.
- `credit_and_timeout.py/json`:실제reward tape의할인산술,원래 시작raw/Tanh timeout재현,동일상태의frozen ReLU value질의. 모두학습·파라미터변경없음.
- 기존원래시작HTML5/Flash증거는`measurements/qwop_speed_gap_20261020/`와`measurements/qwop_flash_best_video_20261020/trajectory.npz`다.

관련 소스: [native reward](../../games/qwop_lyihub/vendor/src/reward_profiles.cpp), [원본 learner](../../games/qwop_lyihub/vendor/scripts/train_ppo.py), [공통 learner](../../algorithms/ppo.py), [기존 speed reward](../../envs/qwop/reward.js), [이전 물리 비교](qwop_lyihub_vs_current_flash_20261020.md).
