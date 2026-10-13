# State/reward 편집 구조 검증

2026-10-13에 게임별 state.py/reward.py 분리와 실제 호출 경로를 검증했다. 현재 수정 위치는 [환경 편집 안내](../../envs/README.md)에 정리되어 있다. 이후 폴더 통합 내역은 [환경 정리 검증](../envs_cleanup_validation/README.md)을 참조한다.

| 검사 | 결과 | 자료 |
|---|---|---|
| 최종 전체 회귀 검사 | 230개, 실패/오류/skip 0 | [결과](final/tests.json), [로그](final/tests.log) |
| 편집 동작 | state 축소 → 공간/모델/checkpoint 연결, reward → 학습/평가 연결 | [테스트](../../tests/test_task_editing.py) |
| QWOP 입력 재배치 | 보상·종료 전 관측 유지; derived feature/scale 적용 | 같은 테스트 |
| 기본 동작 | 게임별 400프레임 관측·보상·종료·통계 정확히 일치 | [기존 기준 대조](baseline_comparison.json) |
| 초기 가중치 | 다섯 알고리즘의 state_dict 정확히 일치 | 같은 기준 대조 |
| 배치 성능 | 황새 median 비율 1.040, 고군분투 1.032; QWOP 긴 측정 0.951 | [QWOP 반복 측정](qwop_performance.json) |
| 배포 | 새 Python/JS 파일 포함, checkout 밖 lazy import/check_env/JS loader 통과 | [wheel](wheel.json) |
| 문법·문서 | 75개 Python 파일, 74개 링크 검사 | [구조 검사](structure.json) |

QWOP의 첫 100step 측정은 시간 편차가 커서 200step warmup 뒤 500step씩 7회, 기존/현재 구현을 교대로 재측정했다. 이는 유한 로컬 성능 검사이며 일반적인 속도 향상 주장으로 사용하지 않는다.

초기 전체 검사에는 3입력 synthetic 환경을 대체하는 테스트 하나의 차원 선언 오류가 있었다. 테스트도 새 authoritative GameDefinition.dimensions를 명시하도록 갱신했고 최종 전체 230개 검사를 다시 통과했다. 초기 결과는 상위 tests.json/log에 보존하고 최종 결과는 final/에 분리했다.

기본 입력·보상 수식은 그대로다. 기존 사용자 run, 원본 자산, archive 및 frozen source는 수정하지 않았다. QWOP의 native export는 288필드 ABI를 유지하고 모델용 선택/스케일은 보상 계산 이후에 적용한다. 기존 replay preset과 bounded Q 출력의 차원/배치 제약은 유지하며 맞지 않는 수정은 학습 전에 거부한다.

```powershell
python tools/run_flashgame_tests.py --report-dir docs/task_editing_validation/final
python tools/verify_migration_baseline.py --report docs/task_editing_validation/baseline_comparison.json
python -m tools.benchmark.export_mdp_examples
```
