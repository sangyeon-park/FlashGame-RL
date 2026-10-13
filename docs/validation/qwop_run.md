# QWOP run 보상 검증 (2026-10-13)

기본 task를 `completion_distance`에서 `run`으로 변경했다. 보상 식과 수정 위치는 [QWOP MDP](../mdp/qwop.md#5-기본-run-보상-높이--수직성--제어-힘--전진-속도)에 있다. 기존 task는 별도 수식과 best 기준을 유지한다.

| 검증 | 결과 |
|---|---|
| 공식 tolerance 대조 | 높이·수직성·토크·속도 600개 조합; 최대 절대 오차 1.11e-16 |
| 원본 geometry | 바닥 윗면 y=9.14275, 초기 머리 COM 높이 1.476455m, 신체 12개 총 질량 103.0775 |
| 원본 모터 | 어깨 1000×2, 엉덩이 6000×2, 무릎 3000×2; actual m_motorForce 사용 |
| 보상만 변경한 전이 | Node 원본 375개 전이의 관측·종료·거리·score 동일; 추락과 timeout 포함 |
| 네 backend | Node·embedded·Chrome thread·Chrome process의 보상·관측·누적 return·종료 전 관측 대조 |
| 학습 | PPO/PQN 8 step 저장·평가와 16 step resume; SAC/FlashSAC/FastTD3 16 step update·best/final 저장·재평가 |
| 공개 계약 | intrinsic timeout terminated, 외부 TimeLimit truncated, active mask, autoreset, repeat 실제 frame 수 |
| CLI | `python -m training.train --game qwop --algorithm pqn --task run` 및 `python -m training.evaluate` 실제 실행 |
| 기존 checkpoint | 보존된 landing_dense PQN best를 288차원으로 실제 평가; 기존 return·거리·3297프레임·109.9초·완주율·best 기준과 정확히 일치 |

[공식 대조 데이터](qwop_run_reference.json)에는 외부 tolerance 소스의 SHA256을, [기존 checkpoint 확인](qwop_run_legacy_checkpoint.json)에는 읽기 평가한 모델 hash와 재현된 지표를 저장했다. 인터넷 조회는 구현 검증 시에만 수행했다. 학습은 설정에 저장된 기준값을 사용한다. 작은 학습 검사는 임시 폴더에서 실행했으며 기존 run을 재시작하지 않았다.

## 배치 성능

Chrome 154, CPU 물리, 128개 환경, 6개 process worker, 253차원 입력, repeat1로 측정했다. 원래 reset에서 같은 결정적 행동열을 실행하고 task 순서를 번갈아 배치했다. 초기화는 측정에서 제외하고 자연 종료에 따른 reset과 Python task 비용은 포함했다.

512프레임 워밍업 뒤 512 step씩 7회 측정했다. 회당 65536개 물리 전이다. 기존 completion_distance의 중앙값은 **4.409814초**, run은 **4.363385초**로 시간 차이는 **-1.05%**였다. 10% 이상의 회귀는 관찰되지 않았다. 반복값에는 시스템 부하와 JIT/GC 편차가 있으므로 이 차이를 일반적인 속도 향상으로 해석하지 않는다. [원자료와 소스 hash](qwop_run_performance.json)를 참고한다.

워밍업 64프레임의 [첫 측정](qwop_run_performance_initial.json)은 초기 편차가 커서 최종 비교값으로 사용하지 않았다.

## 재실행

```powershell
python -m unittest discover -s tests -q
python -m unittest tests.test_qwop_run -q
node tools/benchmark/audit_qwop_run.cjs
python -m tools.benchmark.benchmark_qwop_run --warmup 512 --steps 512 --repeats 7 --output performance.json
python -m tools.benchmark.export_mdp_examples
```

전체 회귀 suite는 **235개 테스트**를 통과했다(679.163초). 이후 종료 보고·repeat/mask·serialization·다섯 알고리즘 저장/평가·기존 PPO/PQN resume를 포함한 **집중 검사 20개**와 **기본 환경 검사 4개**도 통과했다. 검증 범위는 유한 행동열과 짧은 학습이며, 장기 학습 성능이나 관측의 엄밀한 Markov 완전성을 증명하는 결과가 아니다.
