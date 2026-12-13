# 실험용 humanoid+speed 보상

기존 Humanoid Run 보상은 자세 품질과 전진을 함께 보상한다. 가장 빨리
완주하는 목적과 episode return 최대화가 일치하지 않을 수 있다.
`humanoid+speed`는 속도 항을 바꾼 별도 실험 task다. 기본 `humanoid`/`run`,
기존 checkpoint와 실행 중인 학습의 보상은 유지한다.

```text
q = height * upright * control
x = clip(COM_speed / target_speed, 0, 1)
기존: r = q * (1 + 5*x) / 6
실험: r = q * (0.02 + 0.98*x*x)
```

머리 높이, 몸통 수직성, 실제 모터 토크의 제어 항, COM 계산, 관측, 키 입력,
물리와 정상 착지·추락·시간 제한은 동일하다. 시간 비용·완주 보너스·실패
정산은 추가하지 않는다. 실제 진행한 각 프레임에서 autoreset 이전 상태로
계산한다. reward 범위는 `[0,1]`이다.

속도가 음수 또는 0이면 속도 항은 `.02`, 목표의 절반이면 `.265`, 목표
속도 이상이면 `1`이다. `.02`는 from-scratch 학습에서 약한 자세 보상은
남기면서 정지 보상 누적을 줄이기 위한 실험 설계값이다. 최적값이라고
검증된 수치는 아니다.

## 속도 항을 바꾼 이유

품질 q와 속도 v가 일정하고 `0<v<V`이며 고정 거리 D를 주행한다고
단순화하면, 기존 보상의 총합은 아래와 같다. 시간 비용 c도 표시했다.

```text
기존 총합 ≈ 30*D * (q/(6*v) + 5*q/(6*V) - c/v)
실험 총합 ≈ 30*D*q * (.02/v + .98*v/V²)
```

기존 식의 선형 속도 부분은 이 가정에서 주로 거리에 대한 보상이 된다.
정지 기본 보상의 누적은 느릴수록 커진다. 실험 식은 `v > V*sqrt(.02/.98)`에서
속도가 높을수록 총합이 증가한다. V=3이면 이 경계는 약 `.429m/s`다.
자세·토크·속도가 실제로 변하며 COM 이동 거리와 몸통 거리가 다르기 때문에
실제 정책 전체에 대한 순위 보장은 아니다. gamma에 따른 할인도 별개다.

기존 성공 궤적을 V=3으로 다시 계산하면, 원래 식은 49.63초 궤적에
962.08점을, 44.07초 궤적에 936.84점을 주었다. 실험 식에서는 각각
640.78점과 705.04점이다. 이는 고정 궤적의 재계산이며 새로 학습한 성능이 아니다.
초기 저속 보상 신호가 약해져 학습이 어려워질 가능성은 fresh 실험으로 검증한다.

## 선택 방법과 기록

`flashgame_rl.make('qwop', task='humanoid+speed')` 또는 학습 CLI의
`--task humanoid+speed`로 선택한다. 전체 기본 환경 설정을 포함한 선택용
preset은 `configs/games/qwop_humanoid_speed.json`이다. H/V와 환경 설정은
저장된 resolved config를 따른다. 이 preset의 V는 기본 reference 값이며
캠페인 비교에서는 V=3을 명시적으로 유지한다.

### 기본 보상만 비교하는 후속 실험

`qwop_run_speed_baseline`은 제곱 속도 항의 기본값 a이며 식은
`a + (1-a)*clip(v/V,0,1)^2`이다. 생략하면 기존 `.02`를 유지한다.
`--qwop-run-speed-baseline 0.16666666666666666` 또는 환경 설정의 같은
키로 a=1/6을 선택할 수 있다. 유한한 [0,1] 범위이며 humanoid+speed에만 적용한다.
선택값은 checkpoint와 resolved config에 저장한다. 과거 checkpoint에서
이 키가 없으면 `.02`로 읽는다.

2026-10-15 후속 실험은 기존 V=3, keys16, seed1 PPO 설정을 그대로 두고
a만 `.02`에서 `1/6`로 바꾼다. 모델·optimizer는 새로 초기화하며 이전
checkpoint는 설정 비교에만 사용한다. 동일 29,999,104프레임 완료 후
정상 착지 시간으로 비교해야 하며, 시작 사실은 개선 결과가 아니다.

Chrome·Node·embedded·process backend가 같은 `envs/qwop/html/reward.js`를 호출한다.
`best.pt`는 평균 episode return 최대, `best_fast.pt`는 정상 착지 최소 시간이다.
서로 다른 보상 task의 raw return은 직접 비교하지 않는다. 주요 비교 대상은
같은 frame budget의 정상 완주 시간과 성공한 checkpoint 평가 수다.

2026-10-15 05:01 KST에 장시간 fresh 실험을 시작했다. V=3, H=1.3,
keys16과 기존 PPO 설정을 유지하며 movement 항만 바꾼다. 이전 checkpoint의
가중치·optimizer는 전달하지 않고 preflight 모델도 폐기했다. 결과는
`runs/qwop/ppo_speed_20261015_v30_speed_keys16_seed1`과 캠페인의
`v30_speed_keys16` 보고서에 저장한다. 07:14 KST에 29,999,104프레임 학습을 완료했다.
최고 정상 완주는 42.8초, 최종 모델은 43.5초다. 기존 V=2.5의 44.4667초보다
1.6667초 단축했고 V=3 선형 보상의 44.0667초보다 1.2667초 단축했다.
원본 Chrome 게임에서 정상 착지를 재현하고 1285개 관측의 최대 차이 0을 확인했다.
이는 seed=1, 게임 30Hz 기준의 결과이며 여러 seed 우위나 실시간 인증 기록은 아니다.
전체 비교·검증·영상은 `measurements/qwop_speed_campaign_20261015/FINAL_REPORT.md`에 정리했다.
구현 검증용 짧은 학습 모델은 폐기하며 캠페인 성능 결과로 집계하지 않는다.
