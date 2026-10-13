# MDP 문서와 확장 인터페이스 검증

검증 날짜: 2026-10-13. 이번 변경은 게임별 MDP 문서, ABC와 registry, plugin 로드, 새 게임용 generic rollout runner를 추가한다. 원본 자산·보존 코드·기존 사용자 run은 수정하지 않았다.

| 검증 | 결과 | 자료 |
|---|---|---|
| 전체 테스트 | 225개, 실패/오류/skip 0 | [tests.json](tests.json), [전체 로그](tests.log) |
| 기존 물리 기준 | 세 게임 각각 400프레임 관측·보상·종료·통계 정확히 일치 | [baseline](baseline_comparison.json) |
| 초기 모델 | 다섯 알고리즘 state_dict 키·값 정확히 일치 | 같은 baseline 자료 |
| 반복 배치 측정 | 새/기존 median: 황새 0.9988, 고군분투 0.9518, QWOP 1.0435 | 같은 baseline 자료; 유한 로컬 측정 |
| 새 게임·모델·알고리즘 | scalar/vector/tensor와 Gym 등록, PQN/PPO 학습/저장/평가, example_q 공통 CLI | test_extensions의 7개 테스트; 전체 로그 |
| 기존 게임 + 새 모델 | 황새 + residual_q 학습·저장·평가 | [실행 명령](custom_model_stork.json) |
| 이전 checkpoint resume | model 항목 없는 PQN/PPO checkpoint 복사본을 16→24 step으로 계속 학습 | [resume](legacy_resume.json) |
| 추가 계약 | Box 행동 3 API, FPS metadata, stochastic 진단 후 RNG/gradient/hook 보존 | [추가 검사](extra_contracts.json) |
| 등록된 기존 게임의 평가 hook | 세 게임 모두 기존 평가 함수로 실행 | [평가 hook](definition_evaluation.json) |
| 패키징 | wheel에 새 interface/runner 포함; checkout 밖에서 lazy import와 check_env 통과 | [wheel](wheel.json) |
| 문서/문법 | 79개 Python 파일 구문, 46개 문서 링크 | [structure](structure.json) |

재실행:

```powershell
python tools/run_flashgame_tests.py --report-dir docs/extensions_validation
python tools/verify_migration_baseline.py --report docs/extensions_validation/baseline_comparison.json
python -m tools.benchmark.export_mdp_examples
```

MDP 예시 JSON은 원래 reset에서 얻은 실제 simulator 데이터다. 문서의 terminal 정산·경계 상태 계산 예시는 실측 성공 기록으로 표시하지 않는다. QWOP compact 관측의 엄밀한 Markov 완전성이나 모든 SWF 궤적의 동등성을 주장하지 않는다.

기존 세 게임은 기존 전문 trainer를 사용한다. 등록 게임의 generic PPO/PQN runner는 flat Box 관측·Discrete 행동·고정 rollout·1프레임 decision을 지원하고 resume를 제공하지 않는다. 다른 수집 방식·공간·checkpoint는 AlgorithmDefinition의 trainer/evaluator로 확장한다. 실행 예제 게임/알고리즘은 interface 검사용이며 benchmark 성능 비교 대상으로 추가하지 않았다.
