# Gamma 0.99 대 1.0: seed7 단일 대응 실험 결과

gamma1 변경은 이번 실험에서 성능을 개선하지 못했고 승률이 낮아졌다.
두 실험 모두 29,999,104전이, best/final 각260경기 평가, launcher exit0으로 완료했다.
초기 모델 해시와 seed7, 환경 설정, 평가 설정은 동일하며 learner 설정 차이는 gamma뿐이다.
이전 체크포인트를 로드하지 않고 각각 처음부터 학습했다.

| gamma | best 체크포인트 전이 | best260경기 | final260경기 | 학습 시간 | 평가 포함 총시간 |
|---|---:|---|---|---|---|
| 0.99 | 15,626,240 | 28승232패, 10.77% | 17승243패, 6.54% | 3시간24분25초 | 3시간29분34초 |
| 1.0 | 3,125,248 | 0승260패, 0% | 0승260패, 0% | 3시간15분27초 | 3시간16분51초 |

모든260경기 평가에서 timeout은0회다. 승률 차이는 best -10.77%p, final -6.54%p다.
gamma.99는 학습 중 L0/L1을 영구 제외했고 gamma1은 제외된 난이도가 없다.
두 실험 모두 final 체크포인트는29,999,104전이다.
gamma1 final의 평가 득점 합계는5:3900이며 best는0:3900이다.
best 선택은26경기 승률이며 동률이면 기존 best를 유지하므로,
gamma1의 best는 첫 평가 체크포인트에 머물렀다.

128환경×32프레임, 미니배치128, epochs2, AdamW lr0.0001,
lambda0.95, 비종료 프레임당-0.01, 종료 승리+1/패배·timeout-1을 유지했다.
이 결과는 단일 seed 대응 실험이다. 다른 seed의 결과나 실패 원인까지 확정하지 않는다.
늦은 승리의 할인 소실을 줄인다는 동기만으로 성능 개선을 보장할 수 없었다.

실제 PID 종료, manifest/config 일치, 동일 초기 해시, 동일 평가 설정,
best/final 감사의260경기 수와 체크포인트 경로·step, study completed와 exit0을 확인했다.
두 학습의 launcher/pipeline stderr는 모두0바이트다.
후속 시작 직후 발생했던 감시 경로 갱신 오류는 별도 reconciliation 기록으로 보존했고
학습 재시작이나 동결 소스 수정 없이 감시 포인터만 복구했다.

기계 판독용 결과: `measurements/pikachu_gamma1_final_comparison.json`.
캠페인 경로: `measurements/pikachu_gamma1_campaign.json`.
후속 group의 `final_campaign_verification.json`에도 동일한 검증 결과를 저장했다.
사용자가 승인한 추가 실험1회를 마쳤으며 새로운 실험은 시작하지 않는다.
