# 현재 로깅 전체 목록

이 문서는 2026-10-04 로깅 변경 전의 기록이다. 아래 CSV 열과 태그는 당시 목록이며,
현재 적용된 사용자 지정 TensorBoard 항목은 [LOGGING_DESIGN.md](LOGGING_DESIGN.md)에 있다.
학습/평가/에피소드 CSV는 변환 후 삭제했다.

아직 어떤 지표도 제거하지 않았다. 아래는 현재 항목 목록이며 개편 제안이 아니다.

학습 CSV 78개 열: PQN은 39개, PPO는 47개 열에 실제 값이 있다. 평가 CSV는 18개, 에피소드 CSV는 11개 열이다.

TensorBoard scalar는 최근 PQN 51개, PPO 59개이며 텍스트 2개씩이다. 미사용 기능은 빈 CSV 열만 있고 scalar는 생성되지 않는다.

## 학습 CSV

| 항목 | TensorBoard 태그 | 설명 |
|---|---|---|
| `iteration` | CSV만 | 완료한 rollout 학습 반복 횟수. |
| `global_step` | CSV만 | 모든 병렬 환경에서 누적한 전이 수. TensorBoard X축. |
| `episodes` | `train/completed_episodes` | 학습 중 누적 완료 에피소드 수. |
| `epsilon` | `train/epsilon` | PQN 무작위 행동 확률. PPO에는 값 없음. |
| `learning_rate` | `train/learning_rate` | 현재 optimizer 학습률. |
| `weight_decay` | `train/weight_decay` | 현재 optimizer weight decay 계수. |
| `loss` | `train/loss` | PQN은 TD 손실, PPO는 최종 전체 손실. 알고리즘마다 의미가 다름. |
| `td_loss` | `train/td_loss` | PQN TD target과 선택한 행동 Q 예측 사이의 MSE 또는 Huber 손실. 현재 PQN loss와 중복. |
| `total_loss` | `train/total_loss` | 실제 최적화한 손실. PQN은 TD+SIGReg, PPO는 policy-entropy 보너스+가중 value+SIGReg. SIGReg가 없는 PQN은 loss/td_loss와 동일. |
| `sigreg_loss` | `train/sigreg_loss` | SIGReg 정규화 손실, 활성화한 run에서만 기록. |
| `sigreg_weighted_loss` | `train/sigreg_weighted_loss` | sigreg_lambda를 곱해 전체 목적함수에 더한 항. |
| `sigreg_real_loss` | `train/sigreg_real_loss` | 특성함수 실수부와 목표 정규분포의 차이. |
| `sigreg_imaginary_loss` | `train/sigreg_imaginary_loss` | 특성함수 허수부와 목표 정규분포의 차이. |
| `mean_q` | `train/mean_q_value` | PQN minibatch에서 실제 선택한 행동의 Q(s,a) 평균. 게임 난이도 q와 별개. |
| `recent_mean_frames` | `train/episode_frames_mean_50` | 최근 완료된 최대 50개 학습 에피소드의 평균 길이. 탐험 포함. |
| `recent_mean_safe_frames` | `train/safe_frames_mean_50` | 최근 최대 50개 에피소드의 평균 safe_frames. 게임별 정의는 아래 참조. |
| `recent_mean_return` | `train/episode_return_mean_50` | 최근 최대 50개 에피소드의 평균 reward 합. 탐험 포함. |
| `max_training_q` | `train/max_difficulty_q` | 학습 시작 이후 누적 최대 환경 q. 황새는 난이도, 고군분투는 level+1. |
| `elapsed_seconds` | `runtime/elapsed_seconds` | 학습 루프 시작 이후 총 경과 시간. 평가와 로깅 포함, 최초 baseline 등 준비 단계 제외. resume 이전 시간 포함. |
| `v_min` | `train/v_min` | 이번 rollout의 최소 내부 속도 상태. 황새 v, 고군분투 dy. |
| `v_max` | `train/v_max` | 이번 rollout의 최대 내부 속도 상태. |
| `v_abs_max` | `train/v_abs_max` | 이번 rollout min/max 절댓값 중 큰 값. |
| `v_min_so_far` | `train/v_min_so_far` | 학습 시작 이후 누적 최소 내부 속도 상태. |
| `v_max_so_far` | `train/v_max_so_far` | 학습 시작 이후 누적 최대 내부 속도 상태. |
| `v_abs_max_so_far` | `train/v_abs_max_so_far` | 누적 min/max 절댓값 중 큰 값. |
| `effective_rank` | `plasticity/effective_rank` | 마지막 hidden post-ReLU feature의 singular value 합 99%를 설명하는 최소 개수. entropy 기반 effective rank가 아님. |
| `dormant_neuron_ratio` | `plasticity/dormant_neuron_ratio` | 표본에서 활성값이 항상 0인 hidden neuron 비율. 현재 threshold tau=0. |
| `average_unit_sign_entropy` | `plasticity/average_unit_sign_entropy` | hidden pre-ReLU 부호(양수/비양수)의 이진 엔트로피 평균, 0~1 bit. |
| `dormant_neuron_ratio_layer_1` | `plasticity/dormant_neuron_ratio_layer_1` | 첫 번째 hidden layer의 dormant 비율. |
| `dormant_neuron_ratio_layer_2` | `plasticity/dormant_neuron_ratio_layer_2` | 두 번째 hidden layer의 dormant 비율. |
| `average_unit_sign_entropy_layer_1` | `plasticity/average_unit_sign_entropy_layer_1` | 첫 번째 hidden layer의 부호 엔트로피 평균. |
| `average_unit_sign_entropy_layer_2` | `plasticity/average_unit_sign_entropy_layer_2` | 두 번째 hidden layer의 부호 엔트로피 평균. |
| `plasticity_sample_size` | `plasticity/sample_size` | plasticity 측정에 사용한 rollout observation 수. 기본 hidden width만큼, 현재 보통 256. |
| `plasticity_seconds` | `runtime/plasticity_seconds` | 이번 plasticity 측정에 걸린 시간. 누적 아님. |
| `weight_norm` | `plasticity/weight_norm` | 전체 eligible weight를 이어 붙인 L2 norm. bias와 normalization weight 제외, 출력 weight 포함. |
| `weight_norm_linear_1` | `plasticity/weight_norm_hidden_1` | 첫 번째 hidden Linear weight의 Frobenius norm. |
| `weight_norm_linear_4` | `plasticity/weight_norm_hidden_2` | 두 번째 hidden Linear weight의 Frobenius norm. |
| `weight_norm_final` | `plasticity/weight_norm_output` | PQN Q 출력 또는 PPO actor 출력 weight norm. |
| `plasticity_global_step` | CSV만 | plasticity를 실제 측정한 global_step. CSV 보조 열. |
| `training_seconds` | CSV만 | 누적 rollout 수집/업데이트 구간 시간. 현재 plasticity 측정 시간도 이 구간에 포함. |
| `evaluation_seconds` | `runtime/evaluation_seconds` | 학습 중 수행한 greedy 평가의 누적 시간. |
| `timesteps_per_second` | `runtime/timesteps_per_second` | global_step / elapsed_seconds로 계산한 누적 전이 처리량. |
| `recent_clear_rate` | `train/clear_rate_mean_50` | 최근 최대 50개 에피소드의 클리어율. 고군분투에서 의미 있음. 황새는 현재 0이 기록됨. |
| `mean_value` | `train/mean_value` | PPO minibatch에서 예측한 상태가치 V(s) 평균. |
| `policy_loss` | `train/policy_loss` | PPO clipping을 적용한 정책 목적함수 손실. |
| `value_loss` | `train/value_loss` | PPO 가치 예측 손실. 현재 구현은 제곱 오차에 1/2 적용, 설정에 따라 value clipping. |
| `policy_entropy` | `train/policy_entropy` | PPO 정책의 행동 확률분포 엔트로피, 자연로그 단위. 평가 행동 빈도 엔트로피와 다름. |
| `old_approx_kl` | `train/old_approx_kl` | PPO 이전/새 정책의 KL 근사 -mean(logratio). 유한 표본에서 음수도 가능. |
| `approx_kl` | `train/approx_kl` | PPO KL 근사 mean(ratio-1-logratio). 업데이트 변화량 진단. |
| `clip_fraction` | `train/clip_fraction` | PPO probability ratio가 clip 범위를 벗어난 표본 비율. |
| `explained_variance` | `train/explained_variance` | PPO rollout의 업데이트 전 V 예측이 return 분산을 설명하는 정도. return 분산이 0이면 빈 값. |
| `rollout_terminal_coverage` | `train/rollout_terminal_coverage` | PPO 표본 중 이후 episode 종료(terminated/truncated)가 현재 rollout 안에 포함되는 비율. gamma=lambda=1이고 모든 종료 bootstrap이 0인 유한 과제에서는 이 부분의 return target이 완전한 Monte Carlo 수익이다. 다른 설정에서 이 비율만으로 불편 추정량을 보장하지 않는다. |
| `ppo_update_epochs` | `train/ppo_update_epochs` | 해당 rollout에서 실제 수행한 PPO epoch 수. target_kl로 줄어들 수 있음. |
| `ppo_optimizer_steps` | `train/ppo_optimizer_steps` | 해당 rollout에서 수행한 PPO minibatch optimizer update 수. 누적값 아님. |
| `weight_norm_value_head` | `plasticity/weight_norm_value_output` | 공유 trunk PPO critic 출력 weight norm. PQN에는 값 없음. |
| `effective_rank_actor` | `plasticity/effective_rank_actor` | 과거 분리형 PPO의 actor 마지막 hidden feature rank. 현재 공유 trunk PPO/PQN에서는 빈 열. |
| `dormant_neuron_ratio_actor` | `plasticity/dormant_neuron_ratio_actor` | 과거 분리형 PPO의 actor hidden dormant 비율. 현재 공유 trunk PPO/PQN에서는 빈 열. |
| `dormant_neuron_ratio_actor_layer_1` | `plasticity/dormant_neuron_ratio_actor_layer_1` | 과거 분리형 PPO의 actor hidden layer 1 hidden dormant 비율. 현재 빈 열. |
| `dormant_neuron_ratio_actor_layer_2` | `plasticity/dormant_neuron_ratio_actor_layer_2` | 과거 분리형 PPO의 actor hidden layer 2 hidden dormant 비율. 현재 빈 열. |
| `average_unit_sign_entropy_actor` | `plasticity/average_unit_sign_entropy_actor` | 과거 분리형 PPO의 actor hidden 부호 엔트로피. 현재 공유 trunk PPO/PQN에서는 빈 열. |
| `average_unit_sign_entropy_actor_layer_1` | `plasticity/average_unit_sign_entropy_actor_layer_1` | 과거 분리형 PPO의 actor hidden layer 1 hidden 부호 엔트로피. 현재 빈 열. |
| `average_unit_sign_entropy_actor_layer_2` | `plasticity/average_unit_sign_entropy_actor_layer_2` | 과거 분리형 PPO의 actor hidden layer 2 hidden 부호 엔트로피. 현재 빈 열. |
| `weight_norm_actor_0` | `plasticity/weight_norm_actor_hidden_1` | 과거 분리형 PPO의 actor 첫 hidden weight norm. 현재 빈 열. |
| `weight_norm_actor_2` | `plasticity/weight_norm_actor_hidden_2` | 과거 분리형 PPO의 actor 둘째 hidden, Tanh 구조 weight norm. 현재 빈 열. |
| `weight_norm_actor_3` | `plasticity/weight_norm_actor_hidden_2` | 과거 분리형 PPO의 actor 둘째 hidden, ReLU 구조 weight norm. 현재 빈 열. |
| `weight_norm_actor_4` | `plasticity/weight_norm_actor_output` | 과거 분리형 PPO의 actor 출력, Tanh 구조 weight norm. 현재 빈 열. |
| `weight_norm_actor_6` | `plasticity/weight_norm_actor_output` | 과거 분리형 PPO의 actor 출력, ReLU 구조 weight norm. 현재 빈 열. |
| `effective_rank_critic` | `plasticity/effective_rank_critic` | 과거 분리형 PPO의 critic 마지막 hidden feature rank. 현재 공유 trunk PPO/PQN에서는 빈 열. |
| `dormant_neuron_ratio_critic` | `plasticity/dormant_neuron_ratio_critic` | 과거 분리형 PPO의 critic hidden dormant 비율. 현재 공유 trunk PPO/PQN에서는 빈 열. |
| `dormant_neuron_ratio_critic_layer_1` | `plasticity/dormant_neuron_ratio_critic_layer_1` | 과거 분리형 PPO의 critic hidden layer 1 hidden dormant 비율. 현재 빈 열. |
| `dormant_neuron_ratio_critic_layer_2` | `plasticity/dormant_neuron_ratio_critic_layer_2` | 과거 분리형 PPO의 critic hidden layer 2 hidden dormant 비율. 현재 빈 열. |
| `average_unit_sign_entropy_critic` | `plasticity/average_unit_sign_entropy_critic` | 과거 분리형 PPO의 critic hidden 부호 엔트로피. 현재 공유 trunk PPO/PQN에서는 빈 열. |
| `average_unit_sign_entropy_critic_layer_1` | `plasticity/average_unit_sign_entropy_critic_layer_1` | 과거 분리형 PPO의 critic hidden layer 1 hidden 부호 엔트로피. 현재 빈 열. |
| `average_unit_sign_entropy_critic_layer_2` | `plasticity/average_unit_sign_entropy_critic_layer_2` | 과거 분리형 PPO의 critic hidden layer 2 hidden 부호 엔트로피. 현재 빈 열. |
| `weight_norm_critic_0` | `plasticity/weight_norm_critic_hidden_1` | 과거 분리형 PPO의 critic 첫 hidden weight norm. 현재 빈 열. |
| `weight_norm_critic_2` | `plasticity/weight_norm_critic_hidden_2` | 과거 분리형 PPO의 critic 둘째 hidden, Tanh 구조 weight norm. 현재 빈 열. |
| `weight_norm_critic_3` | `plasticity/weight_norm_critic_hidden_2` | 과거 분리형 PPO의 critic 둘째 hidden, ReLU 구조 weight norm. 현재 빈 열. |
| `weight_norm_critic_4` | `plasticity/weight_norm_critic_output` | 과거 분리형 PPO의 critic 출력, Tanh 구조 weight norm. 현재 빈 열. |
| `weight_norm_critic_6` | `plasticity/weight_norm_critic_output` | 과거 분리형 PPO의 critic 출력, ReLU 구조 weight norm. 현재 빈 열. |

## 평가 CSV

| 항목 | TensorBoard 태그 | 설명 |
|---|---|---|
| `iteration` | CSV만 | 평가한 checkpoint의 rollout iteration. |
| `global_step` | CSV만 | 평가한 checkpoint의 학습 전이 수. |
| `frames` | `eval/episode_frames` | 황새: 평가 1회 종료까지 프레임 수. 고군분투: 평가 에피소드들의 평균 길이. |
| `safe_frames` | `eval/safe_frames` | 황새: 살아 있고 다음 각도가 안전 범위 [-110,80]에 있는 프레임 수. 고군분투: 사망 프레임 제외 길이의 평균. |
| `q` | `eval/difficulty_q` | 황새: 종료 시 난이도 계수. 고군분투: 종료 level+1의 평균. |
| `distance_m` | `eval/distance_m` | 황새: 원본 표시 거리. 고군분투: 생성 블록 수의 평균이며 미터 단위가 아님. mean_blocks와 동일. |
| `ep_return` | `eval/episode_return` | 황새: 평가 1회 reward 합. 고군분투: 에피소드 reward 합의 평균. |
| `minimum_safe_margin` | `eval/minimum_safe_margin` | 황새: 안전 구간 내 살아 있던 프레임의 min(b+110,80-b) 최솟값. 고군분투: 상수 0. |
| `terminated` | CSV만 | 황새: 실제 사망 여부. 고군분투 집계: 모든 평가 에피소드가 truncation 없이 종료했는지. 사망과 성공을 모두 포함. |
| `truncated` | CSV만 | 황새: 평가 시간 제한 도달 여부. 고군분투: 하나라도 제한 도달/미완료 에피소드가 있는지. |
| `action_entropy` | `eval/action_entropy` | 평가 전체 행동 빈도로 계산한 Shannon entropy, 자연로그 단위. 정책 자체의 entropy와 다름. |
| `elapsed_seconds` | `eval/duration_seconds` | 이번 greedy 평가 실행 시간. |
| `is_best` | CSV만 | 이 평가로 best checkpoint가 갱신됐는지. |
| `v_min` | `eval/v_min` | 평가 중 내부 속도 상태 최솟값. 고군분투 여러 에피소드를 통틀어 측정. |
| `v_max` | `eval/v_max` | 평가 중 내부 속도 상태 최댓값. |
| `v_abs_max` | `eval/v_abs_max` | 평가 min/max 절댓값 중 큰 값. |
| `clear_rate` | `eval/clear_rate` | 고군분투 평가 에피소드 중 goFinish 엔딩 진입 비율. 황새에는 빈 열. |
| `mean_blocks` | `eval/mean_blocks` | 고군분투 평균 생성 블록 수. 건넌 장애물 수나 점수가 아님. 황새에는 빈 열. |

## 에피소드 CSV

| 항목 | TensorBoard 태그 | 설명 |
|---|---|---|
| `episode` | CSV만 | 학습 중 누적 완료 에피소드 번호. |
| `global_step` | CSV만 | 해당 에피소드가 종료된 학습 전이 수. |
| `environment` | CSV만 | 종료한 병렬 환경의 index. |
| `frames` | CSV만 | 해당 에피소드의 종료까지 프레임 수. |
| `safe_frames` | CSV만 | 해당 에피소드의 게임별 안전 생존 프레임 수. |
| `q` | CSV만 | 황새 종료 난이도. 고군분투 종료 level+1. |
| `distance_m` | CSV만 | 황새 원본 표시 거리. 고군분투 생성 블록 수. |
| `ep_return` | CSV만 | 해당 에피소드의 reward 합. |
| `terminated` | CSV만 | 환경 종료 여부. 황새는 사망, 고군분투는 사망 또는 성공. |
| `truncated` | CSV만 | 설정한 max_episode_steps로 종료됐는지. |
| `cleared` | CSV만 | 고군분투 goFinish 진입 여부. 황새에서는 현재 False. |

## CSV 열 외의 TensorBoard 항목

| 태그 | 설명 |
|---|---|
| `eval/best_safe_frames` | 현재 선택된 best checkpoint의 safe_frames. 고군분투 best는 클리어율/블록 수로 선택하므로 이 값이 단조 증가하지 않을 수 있다. |
| `baseline/random_safe_frames` | 학습 전 무작위 정책의 안전 생존 프레임. 시작 step 0에 기록. |
| `baseline/random_episode_return` | 학습 전 무작위 정책의 reward 합. 고군분투는 평균. |
| `run/config` | 설정, 모델 구조, 소스 해시, 환경 정의를 담은 텍스트. |
| `run/startup_summary` | 모델과 hyperparameter 요약 텍스트. |

## 평가 JSON에만 추가로 남는 항목

| 항목 | 설명 |
|---|---|
| `action_counts` | 평가 행동별 횟수. 황새 left/none/right, 고군분투 release/press. |
| `scope` | 모델 평가/엔진 검증 등 결과 범위를 설명하는 문자열. |
| `evaluation_episodes`, `evaluation_seed` | 고군분투 평가 횟수와 난수 seed. |
| `episodes[]` | 고군분투 개별 평가 기록: frames, safe_frames, level, blocks, ep_return, cleared, truncated. |

## 실행 상태와 재현 정보

`status.json`에는 학습 지표와 best_eval 외에 `state`, `algorithm`, `run_kind`, `total_timesteps`,
`total_iterations`, `output`, `remaining_seconds_estimate`, 완료 시 `final_eval`, `completed_at`, 오류 시 `error`가 있다.
`results.json`은 이 상태와 `metadata`, `random_baseline`을 함께 저장한다.

`config.json`/`run/config`에는 알고리즘·환경 hyperparameter 전체, game, 실행 seed와 torch 초기 seed,
요청/실제 학습량, 평가 및 진단 interval, 모델 구조·parameter 수, device/GPU/Python/torch/numpy 버전,
optimizer/SIGReg/plasticity 정의, 행동·관측 의미, 구현 reference, SWF/소스 해시, 실행 시작 시각과 resume 이력이 저장된다.
이 값들은 반복되는 성능 곡선이 아니라 실행 재현용 설정이다.

## 읽을 때 주의할 점

- 고군분투의 distance_m과 mean_blocks는 같은 값이다. q는 level+1, minimum_safe_margin은 0이다.
- 고군분투 dy는 점프에서 y-=dy, rope에서 y+=dy로 적용된다. 이름 v를 실제 수직 속도로 해석하면 안 된다.
- mean_q는 신경망 Q 예측이고, max_training_q 및 평가 q는 게임 진행 상태다.
- plasticity 통계는 매 iteration이 아니라 첫 iteration, 설정 interval, 마지막 iteration에서 측정한다.
- 학습 최근 50개 평균은 완료 에피소드만 대상으로 하고 탐험이 포함된다. eval은 argmax 정책이다.
- 과거 분리형 actor/critic 열 24개는 현재 두 run에서 모두 비어 있다.
- 현재는 사망 원인, 로프 성공률, 레벨별 도달률, 동전/점수, 신뢰구간을 정규 학습 로그에 기록하지 않는다.
- 기본 logging 코드는 그대로이며 사용자가 선택한 뒤 정리할 수 있다.

## 근거

- [TensorBoard 태그](/D:/RL-walk-the-stork/RL/tensorboard_logging.py)
- [학습 CSV/상태/평가 기록](/D:/RL-walk-the-stork/RL/train_pqn.py:295)
- [PQN 학습 통계](/D:/RL-walk-the-stork/RL/agent.py:80)
- [PPO 학습 통계](/D:/RL-walk-the-stork/RL/ppo_agent.py:96)
- [plasticity 정의](/D:/RL-walk-the-stork/RL/plasticity.py)
- [실제 기록된 열과 이벤트 목록](/D:/RL-walk-the-stork/measurements/logging_inventory_20261004.json)
