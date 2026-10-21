# Flash PPO 목표 속도 V=2.5 재학습

## 최종 결과 (2026-10-20 16:16:40 KST)

29,999,104 프레임 완료, launcher exit0, study completed. 본학습 소요 1시간 56분 29초. best/best_fast/final 독립 평가 모두 완주, 각각 51.4667/51.1667/52.6667초였다. 이전 V=3.0의 최고 51.1333초 대비 새 최고는 1프레임 느리고, 최종 모델은 기존 53.2초보다 0.5333초 빠르다.

새 best_fast의 별도 greedy 궤적에서도 1,535프레임 완주를 재현했다. COM 속도 평균 1.96037m/s, 최대 2.34840m/s, 속도 보상 항 평균 0.63262, 최대 0.88240, 2.5m/s 포화 0프레임이다. V=3.0 최고 모델의 평균 속도 1.96086m/s와 거의 같아서 이번 한 쌍의 실험에서는 V 감소만으로 최고 기록이 개선되지 않았다. 보상 척도가 다르므로 raw return 증가는 속도 개선이 아니다.

상세 결과와 모든 검증 경로: `measurements/qwop_flash_direct_scratch_v2p5_20261020_141914/RESULTS.md`, `final_verification.json`, `speed_reward_analysis.json`, `best_fast_trajectory.npz`. 종료 후 추가 학습은 하지 않는다.

사용자 요청: V만 3.0에서 2.5m/s로 변경하여 한 번 더 처음부터 학습하고 결과 확인.

## 권위 실행

- Group: `measurements/qwop_flash_direct_scratch_v2p5_20261020_141914`
- Run: `runs/qwop-flash/ppo_html5_record_seed2_direct_scratch_v2p5_20261020_141914`
- Manifest: group의 `manifest.json`
- 본학습 시작: 2026-10-20 14:19:59 KST
- launcher PID 73344 / pipeline PID 75948 (시작 시 확인한 PID이며 이후 재확인 필요)
- 예산: 29,999,104 물리 프레임, 새 모델/optimizer, seed 2, resume 없음
- 이전 V=3.0: `runs/qwop-flash/ppo_html5_record_seed2_direct_scratch_20261020_112241`

## 변경과 검증

학습 config 35개 항목은 이전 실행과 완전히 동일하다. 환경 config 차이는 `target_speed: 3.0 -> 2.5` 한 항목뿐이다. 모델은 253→512 ReLU→512 ReLU→policy 16/value 1, 공유 trunk, LayerNorm 없음, 401,425 parameters다. 초기 모델 hash는 이전 실행과 같은 `c9d9e928172ff7338cd5e0e797aa578a9c8399ff7df722739dec8c606e420e28`이다. 전체 적용 설정은 group `preview.json`에 저장했다.

기존 direct 보상이 V=3.0을 코드에 고정하고 있어, FlashConfig → FlashBatch → DirectRunner → Node worker → reward 함수로 target_speed를 전달하도록 바꿨다. 물리와 controller, 관측 인코딩은 변경하지 않았다. 기존 V=3.0 기본 동작은 보존했다. 컴파일된 Ruffle 학습 보상은 계속 V=3.0만 지원하며 다른 값을 요청하면 오류를 낸다.

- 새로운 reward target 검사와 기존 direct/encoding 회귀 검사: 10개 통과.
- 기존 best_fast의 1,534프레임 원본 시작 행동열을 frozen source에서 V=3.0/2.5로 재생했다.
- 모든 288개 관측의 float32 비트가 기존 native 궤적 및 두 target 사이에서 매 프레임 정확히 일치했다.
- V=3.0 통계도 기존 기록과 비트 단위 동일했다. V=2.5에서는 보상과 누적 return만 달라졌고 종료/거리/점수 등은 동일했다.
- 이 기존 정책은 두 목표 모두에 도달하지 않아 프레임 보상이 1.44배가 됐다. 평균 0.3904468 → 0.5622434. 이 값은 새 학습 성능이 아니라 기존 정책으로 보상 변경을 검증한 값이다.
- Frozen source 697개 hash 검증. PPO, optimizer, 모델, trainer, 인코딩, 물리 자산과 reward 함수 밖 scene 코드는 이전 실행과 동일하다.

## 시작 확인

`reward_change_validation.json`, `preflight.json`, `startup_audit.json`에 증거를 저장했다. 4,096프레임 사전 점검은 폐기했다. 본학습 첫 checkpoint는 global_step 4,096, iteration 1, optimizer step 64이며 group의 `first_update.pt`로 보존했다. resume_global_step은 0이다. 초기 entropy 2.69260, approximate KL 0.01811, 평균 preclip gradient norm 2.41980으로 유한한 업데이트를 확인했다.

첫 준비 group `measurements/qwop_flash_direct_scratch_v2p5_20261020_141715`에서는 WMI 백그라운드 환경의 PATH에 Node가 없어 학습 이전의 preflight 시작 단계에서 종료됐다. 해당 로그는 보존했다. 새 권위 실행에서는 기존 도구와 같은 Node v24.19.0 경로를 명시했고 launcher가 inherited tool job 밖에 있음을 확인했다. 실패한 준비 실행을 resume한 것이 아니다.

## 결과 확인 방법

기존 30분 보고 heartbeat `qwop-flash-30`의 대상 manifest를 새 실행으로 바꾸고 ACTIVE로 설정했다. 진행/오류 및 입력 붕괴 지표를 보고하고, 종료하면 best/best_fast/final 독립평가, launcher exit0, study completed를 확인한다. group `result_summary.json`에는 이전 V=3.0 best_fast와의 시간 비교가 생성된다. 기존 best_fast는 51.133333초, final은 53.2초다. 서로 보상 척도가 다르므로 raw return의 대소를 성능 향상으로 해석하지 않는다. 한 seed의 결과는 일반 성공 확률이나 보상 변경의 평균 효과가 아니다. 완료/실패 시 heartbeat를 PAUSED하고 추가 학습을 자동 시작하지 않는다.
