# 공통 프레임 비용 실험 이후 gamma1 단일 후속 실험

사용자가 현재 실험 종료 후 후보 하나만 바꿔 추가 실험 한 번을 실행하도록 승인했다.
성능 개선은 보장할 수 없다. 변경 후보는 PPO gamma 0.99 → 1.0 하나다.

## 비교 조건

현재 실험의 학습뿐 아니라 best/final 각 260경기 평가와 supervisor 정상 종료를
모두 확인한 뒤 후속을 한 번만 시작한다. 초기화 seed7도 그대로 유지하여
초기 모델과 환경 배정이 같은 대응 비교를 만든다. 이전 가중치와 optimizer는 로드하지 않는다.
준비된 두 manifest의 learner config 차이는 gamma 하나이며 env config는 동일하다.
초기 모델 SHA256은 양쪽 모두
`de41534916e3061795d4e29c11bab101e6ddd735c6cdb3d1492378b500547ccd`다.

모델: 35입력 → 512 ReLU → 512 ReLU → 정책18 / 가치1, 290,835 파라미터.
128환경 ×32프레임, batch4096, 미니배치128, epochs2, rollout당64 optimizer steps.
AdamW lr0.0001 고정, lambda0.95, 기타 PPO 설정은 모두 선행 실험과 같다.
상한29,999,104전이 또는 전체13난이도 클리어시 종료한다.
오른쪽 단일 모델, 왼쪽 DuckLL, 매 랠리 랜덤 공x, 1800프레임 제한,
비종료 프레임당 -0.01, 종료 승리+1/패배와 timeout-1,
평가 전승 난이도 영구제외와 다음 자연리셋 재배정도 유지한다.
학습 중26경기와 best/final 각260경기 평가·모델 선택 규칙도 같다.

## 근거와 위험

T프레임에 종료하는 랠리의 시작점 무부트스트랩 할인 리턴은 현재 gamma.99에서
패배/timeout이면 정확히 -1, 승리면 `-1 + 2*.99**(T-1)`이다.
따라서 늦은 승리와 패배의 리턴 차이가 거의 사라진다.
gamma1에서는 패배 `-1-.01*(T-1)`, 승리 `1-.01*(T-1)`이므로
같은 길이 랠리의 승패 차이2가 유지되고 시간 지연 비용도 계속 누적된다.

다만 서로 다른 길이의 랠리에서는 매우 늦은 승리보다 빠른 패배가 높은 리턴을
가질 수 있다. lambda.95는 그대로여서 먼 보상의 직접적인 GAE 전파도 여전히 제한된다.
이 변경이 반드시 승률을 올린다고 주장하지 않는다. 단일 seed 대응 실험이며,
두 실험의 best/final 260경기 승률과 timeout을 비교한다.

## 실행과 확인

캠페인 포인터: `measurements/pikachu_gamma1_campaign.json`.
후속 준비 포인터:
`measurements/pikachu_prepared_right_duckll_framepenalty01_128x32_eval_elimination_gamma1.json`.
후속 group:
`measurements/pikachu_ppo_right_duckll_framepenalty01_128x32_eval_elimination_gamma1_20261023_014749`.

2026-10-23 01:49:06 KST에 hidden WMI 대기 worker PID367612를 등록했다.
호출자 job 밖에서 실행됨, 실제 PID 생성시각/명령줄 일치, stderr0,
후속 output 및 training dispatch가 없는 대기 상태를 확인했다.
선행 active pointer는 유지되며 실제 후속 launch시에만 바뀐다.
소스760개 동결. 기존과 공통인 학습/모델/환경/알고리즘/runtime 소스는 동일하다.
변경 소스는 준비 helper이고 신규 소스는 gamma1 준비 및 대기 실행 모듈이다.

대기 worker는 60초마다 선행 정상 종료 조건을 확인하며 학습 부하는 없다.
선행 실패·감사 누락·실행 신원 불일치면 후속을 시작하지 않고 blocked로 종료한다.
독점 claim과 기존 launch의 중복 방지 조건을 사용하며 불명확한 dispatch도 재시도하지 않는다.
취소가 필요하면 후속 group에 `cancel_queued.json`을 만들면 다음 확인 때 종료한다.
재부팅 후 대기 worker를 자동 복구하지 않는다.

테스트9개 통과(6.156초): 실제128×32 수집과64회 PPO 업데이트 유한성,
정확히 gamma 하나만 변경, 감사/정상종료 gate, 실패 차단, 취소 및 중복 실행 방지.
로그: `measurements/pikachu_gamma_followup_tests_20261023.log`.
실제 launch 직전에도 동일 크기 사전검증을 폐기하고 seed7로 재초기화한다.

기존 30분 자동보고 id30은 이 두 실험을 추적하도록 갱신했다.
선행 완료시 결과와 후속 시작 상태를 보고하고 후속 보고를 이어간다.
후속 전체완료 후 두 실험을 비교하여 한 번 보고하고 자동보고를 중지한다.
추가 실험·연장·재시작은 이번 승인에 포함되지 않는다.
