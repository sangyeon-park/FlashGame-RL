> 구조 개편 전 문서입니다. 현행 사용법은 [README](../../README.md)와 [API](../API.md)를 참조하세요. 게임 규칙과 검증의 당시 범위는 본문을 보존했습니다.

# TensorBoard 로깅

2026-10-04 사용자 지정 항목을 적용했다. 학습 시 CSV를 생성하지 않는다.
이벤트는 `RL/results/{게임}/{run}/tensorboard/`에 저장하며 모든 scalar의 X축은
누적 환경 전이 수인 `global_step`이다. 실제 값이 있는 항목만 기록한다.

## 학습

`train/` 공통 항목: `iteration`, `global_step`, `episodes`, `learning_rate`,
`loss`, `total_loss`, `elapsed_seconds`, `evaluation_seconds`, `timesteps_per_second`.

`train/episode_return`과 `train/score`는 매 에피소드 종료(사망·클리어·시간 제한) 때
개별 값을 기록한다. X축은 해당 에피소드가 종료된 `global_step`이며, 여러 환경이
동시에 끝나면 같은 step에 여러 점을 남긴다. 에피소드 평균으로 대체하지 않는다.

- PQN: `epsilon`, `td_loss`, `mean_q`.
- PPO: `mean_v`(기존 `mean_value`), `policy_loss`, `value_loss`, `policy_entropy`,
  `approx_kl`, `clip_fraction`, `explained_variance`, `rollout_terminal_coverage`.
- SIGReg 사용 시: `sigreg_loss`, `sigreg_weighted_loss`, `sigreg_real_loss`,
  `sigreg_imaginary_loss`.
- 황새오래걷기: rollout 전체의 원시 각속도 `v_min`, `v_max`.
- 고군분투: 최근 최대 50개 완료 에피소드의 `recent_clear_rate`.

`plasticity/`에는 현재 측정 지표 전체를 유지한다:
`effective_rank`, `dormant_neuron_ratio`, `average_unit_sign_entropy`,
`dormant_neuron_ratio_layer_1`, `dormant_neuron_ratio_layer_2`,
`average_unit_sign_entropy_layer_1`, `average_unit_sign_entropy_layer_2`.
설정한 측정 주기에만 기록하며 측정하지 않은 iteration에 값을 복제하지 않는다.

출력층 weight의 Frobenius norm은 다음 태그로 기록한다. Bias는 제외한다.

- `plasticity/weight_norm_actor`: PPO actor의 마지막 Linear weight.
- `plasticity/weight_norm_critic`: PQN 마지막 Q Linear 또는 PPO critic의 마지막 Linear weight.

## 평가

`eval/` 공통 항목: `iteration`, `global_step`, `frames`, `q`, `score`, `ep_return`,
`action_entropy`, `elapsed_seconds`.

- 황새오래걷기: `v_min`, `v_max`. 기존 `eval/distance_m`은 `eval/score`로 이름을 바꿨다.
- 고군분투: `clear_rate`. `q`는 기존 정의인 종료 level+1의 평균이다.

PQN은 greedy, PPO는 argmax 정책으로 모델 환경을 평가한다.
고군분투의 평가 항목은 설정한 평가 에피소드들의 평균이다.

Score는 황새에서 원본 표시 거리(m), 고군분투에서 동전·보너스 점수다.
고군분투 은화는 5점, 금화는 `50−5×level`, 금화 묶음 완료 보너스는 `100+20×level`이다.
원본 `AddNum`처럼 정수로 더하고, `SecurityNumber`의 200점 증가 제한도 적용한다.
따라서 level 6의 220점 보너스는 원본처럼 가산되지 않는다.
동전은 원본 ItemData의 맵별 배치 후보에서 추첨하며 별도 RNG를 사용하므로
기존 맵·정책 RNG, 관측 167차원, reward 및 종료 조건은 유지한다.
과거 고군분투 로그에는 동전 궤적이 없어 score를 소급 생성하지 않는다.

## Baseline과 설정

`baseline_random_episode_return`: 각 게임에서 무작위 정책으로 **100 에피소드**를
실행한 평균 reward 합. 학습과 같은 reward와 평가용 episode 제한을 사용한다.
독립 RNG로 계산하며 seed와 에피소드 수를 config에 저장한다.
Resume할 때 같은 수로 이미 계산된 baseline은 재사용한다.
필요하면 `--baseline-episodes`로 기본 100회를 변경할 수 있다.

Text에는 `run/config`, `run/summary`만 남긴다.
`config.json`, 체크포인트, 시작 설정 문서와 종료/중단 상태 JSON은 재현 및 resume용으로 유지한다.
매 iteration의 JSON 파일 쓰기는 하지 않는다. 최근 클리어 기록은 체크포인트에 저장한다.

기존 10개 run의 선택된 CSV 열을 이벤트로 옮기고 학습/평가/에피소드 CSV를 삭제했다.
이전 이벤트는 `measurements/tensorboard_archive_*/`에 보관했다.
변환 기록은 `measurements/tensorboard_only_migration_20261004.json`에 남긴다.
원본 엔진 검증용 CSV는 이 학습 로깅 변경의 대상이 아니다.
