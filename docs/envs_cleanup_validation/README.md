# envs 정리 내역과 검증

2026-10-13. 환경 소스·문서를 **38개 → 21개**로 줄였다 (`__pycache__` 제외). 수정 안내와 게임별 파일 목록은 [envs/README.md](../../envs/README.md)에 있다.

## 파일별 판단

| 이전 영역 | 판단 / 새 위치 |
|---|---|
| base.py / interfaces.py | 반환값과 확장 계약이 같은 책임이므로 interfaces.py로 통합 |
| tensor.py / gymnasium.py | 공통 API 변환이므로 adapters.py로 통합 |
| builtins.py / registry.py | factory와 등록/설정이 같은 진입 경로이므로 registry.py로 통합 |
| 게임별 환경 파일 + tasks/게임/state.py, reward.py | 게임 폴더 하나로 이동; 수정 목적이 다른 세 파일은 분리 유지 |
| QWOP 보상 wrapper 5개 + repeat | 실제 기능은 필요하지만 파일별 분리는 불필요; qwop/tasks.py에 이름별 구역으로 통합 |
| QWOP native backend 3개 + Node reference class | 모두 기존 실행 모드에 사용됨; qwop/backends.py에 클래스별 구역으로 통합 |
| tasks/value_bounds.py | QWOP legacy checkpoint의 task별 값 범위이므로 qwop/reward.py로 통합 |
| tasks/qwop/source.py | JS runtime 로딩이므로 games/qwop/runtimes/__init__.py로 통합; 물리 전용 자식 프로세스의 Torch 미로딩 유지 |
| resources/qwop_adapter.js, qwop_engine.cjs | 실제 원본 게임 실행 코드이므로 games/qwop/runtimes/adapter.js, engine.cjs로 이동 |
| resources/qwop_reward.js | 이미 native reward.js로 전달만 하던 중복 진입점; 직접 참조로 교체 |
| __init__.py | package import / 배포에 필요한 파일 유지; 없어진 폴더의 package 파일은 제거 |

사용되지 않는 독립 기능은 발견되지 않았다. 기능을 삭제하기보다 책임이 같은 파일을 통합하고 게임별 위치를 맞췄다. 공통 실행 파일 세 개는 게임 수와 무관하게 유지할 수 있고, 새 게임은 보통 `env.py`, `state.py`, `reward.py`, `__init__.py`만 추가한다. 별도 task/backend 파일은 QWOP처럼 실제 추가 기능이 있을 때만 필요하다.

## 보존과 호환 범위

- [manifest.json](manifest.json)은 모든 이전 환경 파일의 크기·SHA-256·새 위치를 기록한다. 이전 내용은 source_before에 보존하고 원본 hash를 확인했다.
- 활성 코드의 import, 테스트 patch 경로, 자산 조회 mapping, package data, 사용자 문서를 새 위치로 연결했다. 옛 내부 `envs.*` import를 위한 전달 파일을 추가하지 않았다. 공개 `flashgame_rl.make*` / 등록 / CLI는 동일하다.
- 기존 runs, checkpoint, frozen source, 대형 measurements는 수정하지 않았다. 기본 물리·관측·보상·학습 설정도 유지한다.
- 이전 검증 보고서와 source snapshot은 당시 내용을 유지한다. 현재 MDP 예시 데이터는 새 소스 위치/hash로 다시 생성한다.

## 검증 기록

- [layout.json](layout.json): 원본 38파일 hash 보존, 활성 Python 161개 구문/import 검사, 현행 문서 링크 76개, 공개 API의 Torch/Chrome 지연 로딩 확인.
- [targeted_fixed/tests.json](targeted_fixed/tests.json): 환경 API, 실제 task 편집, QWOP backend 동등성, 새 게임/모델/알고리즘 확장 검사 24개 통과.
- [wheel.json](wheel.json): 깨끗하게 빌드한 wheel의 envs 코드/자산 20개가 현재 소스 목록과 정확히 일치. 제거한 내부 모듈이 배포에 남지 않는다. 체크아웃 외부에서 추출 wheel의 Gymnasium 환경 검사와 JS 자산 로딩 통과.
- [baseline_comparison.json](baseline_comparison.json): 세 게임 모두 원본 구현의 400프레임 관측·보상·종료·episode 통계와 정확히 일치. 다섯 알고리즘의 초기 state_dict도 정확히 일치. 같은 프로세스에서 이전/현재 구현을 번갈아 5회 측정한 중앙값 비율(현재/이전)은 황새 1.057, 고군분투 1.042, QWOP 0.933으로, 이 조건에서 10% 이상 회귀는 관찰되지 않았다.
- [curriculum_final/tests.json](curriculum_final/tests.json): 최종 curriculum 전이·프로세스 동등성·학습·저장·평가·value bounds 검사 6개 통과.
- [final/tests.json](final/tests.json): 최종 수정 후 전체 **230개 테스트 통과**, 실패·오류·skip 0개. 환경 API, 전이/배치 경계, PPO/PQN 및 replay 알고리즘, checkpoint/resume, metrics, 자원 관리, 확장 플러그인, 실제 state/reward 편집을 포함한다.

첫 targeted 실행에서 파일 통합 중 StepBatch의 dataclass decorator 누락을 발견하고 복구했다. 존재하지 않는 Python test 모듈을 명령에 넣었던 항목도 수정했다. 첫 전체 230개 검사에서는 curriculum의 reward 모듈과 지역 변수 이름 충돌이 2개 검사에서 발견되었다. 이름 분리 및 tensor 참조 수정 후 curriculum 6개를 모두 통과했고 전체 검사를 다시 실행했다. 초기 로그는 targeted / full_before_reward_fix / tasks_fixed에 보존하며, 최종 판단은 수정 후 검사 결과를 사용한다.
