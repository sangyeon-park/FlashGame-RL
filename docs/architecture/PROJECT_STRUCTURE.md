# 현재 프로젝트 구조와 재구성 기준

조사 기준: 2026-10-12, `D:\RL-walk-the-stork`의 실제 파일과 소스 내용.

이 프로젝트는 현재 **① 초기 화면 기반 DDPG/PD, ② 황새 모델 기반 제어와 정확 생존 인증 연구, ③ 황새·고군분투·QWOP 강화학습, ④ 실험 운영과 증거 보존**이 한 작업 폴더에 누적된 형태다. 다음 개편에서는 이 네 영역의 경계를 먼저 정하는 편이 좋다.

사용자 요청에 따라 현재 구조를 분석한 문서만 작성했다. 기존 소스, 폴더 위치, 게임 자산, 체크포인트, 실험 산출물은 변경하지 않았다. 아래 새 구조는 제안이며 적용되지 않았다.

## 1. 조사 범위와 상세 자료

| 자료 | 내용 |
|---|---|
| [FILE_CATALOG.md](FILE_CATALOG.md) | 파일별 설명, 역할 분류, 최상위 함수·클래스와 줄 번호, 내부 import, CLI 옵션, 데이터 경로, 재배치 후보 |
| [FOLDER_INDEX.md](FOLDER_INDEX.md) | `measurements`, 학습 결과, 참고 소스, 자산, `tmp` 등의 주요 하위 폴더 전수 목록과 용량 |
| [DOCUMENT_INDEX.md](DOCUMENT_INDEX.md) | 읽은 문서의 경로·제목과 핵심 프로젝트 문서의 장 구성 |
| [file_inventory.json](file_inventory.json) | 모든 조사 파일의 경로·크기·분류·읽기 여부, 읽은 텍스트의 해시, Python 정적 import 연결 |
| [project_inventory.py](../../tools/project_inventory.py) | 재조사 가능한 표준 라이브러리 기반 분석 스크립트 |

조사 목록은 **12,829개 파일**이다. 새 분석 스크립트 1개를 포함하며, 기존 파일은 12,828개다. 이 분석 문서가 들어 있는 `docs/architecture/`는 자체 재귀 집계를 피하려고 목록에서 제외한다. 용량은 파일 논리 크기의 합이며 약 **237.56GB**다.

- 기존 직접 관리 코드·문서·설정 340개와 분석 스크립트 1개의 내용을 모두 읽었다. 루트 파일 213개도 모두 읽었다.
- 실험 디렉터리의 실행 코드, 추출 ActionScript, 참고 소스, 문서와 작은 JSON까지 합쳐 **2,299개 텍스트 파일**을 전체 읽었다. Python은 실행하거나 import하지 않고 AST로 구조를 추출했다.
- 체크포인트, SWF/실행 파일, 영상·이미지, CSV 데이터, 대형 JSON, 설치된 의존성·캐시, 보존된 실행 당시 소스 사본은 파일 목록과 크기를 조사했다. 이들의 모든 내용을 읽거나 재검증한 것은 아니다.
- JSON 내용 분석은 2,000,000 bytes 이하로 제한했다. 약 600MB에 이르는 정확 산술 결과 JSON을 메모리에 일괄 적재하지 않았다.
- 외부 FFDec 라이선스 `tmp/score_validation_tools/ffdec/lib/avi.montemedia.license.txt` 1개는 UTF-8 디코딩에 실패했다. 실패 경로와 원인은 목록에 남겼으며 프로젝트 Python 구문 분석 오류는 없었다.
- 설명과 의존 그래프는 **구조 분석**이다. 모든 알고리즘의 정확성 검증이나 기존 테스트의 재실행 결과를 뜻하지 않는다. 런타임 import 변경, JavaScript 파일 로딩, 외부 실행 파일 의존성은 별도 확인이 필요하다.

현재 폴더에서 `git status`는 Git 저장소가 아니라는 오류를 반환했다. `.gitignore`와 `.gitattributes`는 존재하지만 이 조사에서는 Git 추적 파일/미추적 파일을 구분할 수 없었다.

## 2. 현재 폴더 지도

```text
RL-walk-the-stork/
├── README.md                       초기 소개 + 황새 인증 연구 링크
├── PROJECT_HISTORY.md              황새 제어·정확 인증 연구 누적 기록, 97개 장
├── environment.yml                 기존 Windows 화면 제어/수학 환경 의존성
├── *.py                            초기 제어, MPC, 탐색, 정확 인증, 테스트가 혼재
├── *.md                            제어 실험과 수학 연구 문서 27개
├── *.as                            SWF에 주입하는 제어 ActionScript 3개
├── run_*.bat / survival_expansion.ps1
├── RL/
│   ├── train.py / train_pqn.py      PQN·PPO 공통 학습 진입점과 구현
│   ├── config.py                   알고리즘·게임 공통 설정
│   ├── agent.py / ppo_agent.py / sac.py / fast_offpolicy.py
│   ├── model.py / ppo_model.py      학습 신경망
│   ├── env.py / physics.py          황새 배치 환경
│   ├── struggling*.py              고군분투 환경과 점수
│   ├── qwop*.py / *.js / *.cjs     QWOP 환경·실행 엔진·보상·실험·운영
│   ├── test_*.py                   학습/게임/자원 관리 테스트
│   ├── assets/                     게임 추출 자료와 원본 QWOP 자산
│   ├── reference/                  고정 출처의 참고 구현·라이선스
│   └── results/                    게임별 학습 결과 + run_support/source 사본
├── emulator/                       Ruffle, 원본 SWF와 실험용 파생 SWF·metadata
├── autopilot_scripts/              추출한 SWF load/enterFrame 코드 2개
├── measurements/                   연구·실측·실행 운영 자료, 별도 실행 코드도 존재
├── images/                         초기 화면 관측용 head.jpeg
├── screenshots/                    초기 화면 제어 관측 이미지
├── result_csv/                     초기 제어 CSV 결과
├── tmp/                            임시 도구·실험 준비 스크립트·FFDec/Java·진단 자료
├── .proof-deps/                    수학 증명용 설치 의존성
├── __pycache__/                    Python 실행 캐시
├── tools/project_inventory.py      이번에 추가한 구조 분석 도구
└── docs/architecture/              이번에 작성한 분석 자료
```

### 폴더 규모

다음 수치는 분석 산출물 폴더를 제외한 조사 시점 목록이다. 하위 폴더 파일을 포함한다.

| 위치 | 파일 수 | 크기(MiB) | 성격 |
|---|---:|---:|---|
| 루트의 직접 파일 | 213 | 1.13 | 소스·테스트·문서·실행 래퍼 |
| `RL/` | 8,418 | 871.91 | 학습 코드 + 결과 + 실행 당시 소스 사본 |
| `measurements/` | 3,014 | 225,141.74 | 인증 결과·실측·실험 운영 자료 |
| `emulator/` | 34 | 53.34 | 엔진·원본·파생 게임 자산 |
| `autopilot_scripts/` | 2 | 0.002 | 게임 내부 추출 코드 |
| `tmp/` | 448 | 214.44 | 외부 도구·임시 코드·진단 자료 |
| `.proof-deps/` | 449 | 272.52 | 설치 의존성 |
| 루트 `__pycache__/` | 185 | 0.86 | 캐시 |
| `images/` | 1 | 0.001 | 템플릿 이미지 |
| `screenshots/` | 19 | 0.69 | 초기 관측 자료 |
| `result_csv/` | 45 | 0.003 | 초기 결과 |

루트 Python은 **174개**, 그중 `test_*.py`가 **52개**다. `RL/` 직속 Python은 **103개**, 그중 `test_*.py`가 **36개**다. `_test_survival_controller.py` 같은 수동 진단은 이 `test_` 집계와 별도다.

## 3. 실행 흐름과 실제 파일 역할

### A. 초기 화면 기반 DDPG / PD 제어

```mermaid
flowchart LR
    M[main.py / DDPG] --> E[env.py / BirdEnv]
    C[controller.py / PD] --> E
    E --> S[state.py / 화면 캡처·템플릿 매칭]
    E --> A[action.py / Windows 키 입력]
    M --> CB[callback.py / 모델 저장]
    S --> I[images/head.jpeg]
```

| 파일 | 역할 |
|---|---|
| `main.py` | stable-baselines3 DDPG 학습. `tmp/` 모델 경로를 사용하며 최상위 코드에서 바로 학습을 시작한다. |
| 루트 `env.py` | 실제 창과 화면 관측을 쓰는 `BirdEnv`. 배치 수식 환경과 다른 환경이다. |
| `action.py` | pywin32·pyautogui로 방향키/Space와 재시작 입력을 보낸다. |
| `state.py` | mss·OpenCV로 화면을 읽고 머리 템플릿 위치와 매칭 점수를 계산한다. |
| 루트 `config.py` | 초기 Ruffle 창 이름·이미지 크기·학습 설정 클래스다. |
| `callback.py` | 학습 보상 기준 모델 저장 콜백이다. |
| `controller.py` | 화면 위치 오차·속도를 이용한 PD와 거리별 gain 조절이다. |
| `run_pd_controller.bat` | Conda 환경 활성화, Ruffle 실행, PD 호출을 연결한다. |

이 경로는 Windows 창 위치·포커스·화면 상태에 의존한다. `RL/env.py`로 파일 이름만 보고 통합하면 안 된다. `main.py`는 구조 조사나 도구가 import할 모듈도 아니다.

### B. 황새 모델 기반 제어 / 실제 엔진 연결

| 영역 | 중심 파일 | 역할 |
|---|---|---|
| 초기 모델·정책 | `survival_model.py`, `survival_policy.py` | dataclass 상태와 제어 정책. 초기 모델에는 각도 wrap이 없다. |
| 화면 연결 | `survival_session.py`, `survival_observer.py`, `run_survival_controller.py` | 프레임 시간·키보드·화면 각도 추정·실행 루프 |
| 탐색 물리 | `search_survival_path.py` | wrap을 포함한 모델 witness 탐색 |
| 온라인 MPC | `online_stable_controller.py` | 안정 곡선 residual을 쓰는 계획 보존형 receding-horizon 제어 |
| 비동기 서버 | `external_planner.py` | HTTP 요청, `int26_v1` 수치 전송, 커밋 입력을 고려한 계획과 취약 구간 복구 |
| 게임 내부 제어 | `feedback_beam.as`, `feedback_stable_online.as`, `feedback_external.as` | SWF 내부 직접 제어 또는 외부 플래너 통신 |
| 빌드 | `build_feedback_autopilot.py`, `build_logged_autopilot.py` | FFDec·Java로 별도 SWF를 생성하고 실행 조건을 기록 |
| 실행·녹화 | `launch_logged_autopilot.py`, `record_*.py`, `open_from_start_manual.py`, `obs_probe.py` | 실제 엔진 실행, trace 수집, 영상/OBS 기록 |
| 엔진 검증 | `verify_online_stable.py`, `verify_external_planner.py`, `verify_rotation_wrap.py`, `verify_q720_recovery.py`, `verify_extended_path.py`, `verify_alternative_path.py` | 빌드/실제 엔진 재생/주입 상태 진단 등 서로 다른 검증 범위 |

```mermaid
flowchart LR
    B[build_feedback_autopilot.py] --> AS[feedback_external.as]
    B --> SWF[emulator의 파생 SWF]
    L[launch / record / verify] --> R[Ruffle]
    SWF --> R
    R <-->|HTTP + int26_v1| P[external_planner.py]
    P --> MPC[online_stable_controller.py]
    MPC --> PH[search_survival_path.py의 wrap 물리]
    R --> LOG[measurements의 trace·실측·녹화]
```

게임 원본, 제어를 삽입한 파생 SWF, 상태 주입 SWF, 기록된 행동 재생은 서로 다른 실험 자산이다. 같은 `emulator/`에 있다는 이유로 원본 하나와 캐시 묶음으로 단순화할 수 없다.

### C. 정확 산술 / 무한 생존·유한 도달 연구

이 영역은 실제 엔진 실행과 별개다. `Fraction`, 큰 정수, 구간·다각형·정수 섬유로 수식 모델의 성질과 유한 경로를 분석한다.

| 구분 | 핵심 파일 | 역할 |
|---|---|---|
| 정확 전이·행동열 | `audit_exact_action_prefix.py`, `exact_integer_walk.py` | 시작점 연결 행동열을 유리수/공통 정수 분모로 재생 |
| 구간·다각형 인증 | `certified_viability.py`, `certified_markov.py`, `certified_branching_union.py`, `exact_backward_viability.py` | 안전 구간·볼록 다각형, wrap 분기, 역상, 후속 합집합 검사 |
| tube 생성 | `build_candidate_markov_tube.py`, `build_finite_markov_tube.py`, `build_backward_markov_tube.py`, `build_branching_markov_tube.py` | 후보 계산과 독립 검사 대상 생성 |
| 긴 유한 경로 | `continue_exact_prefix.py`, `extend_exact_action_prefix.py`, `extend_exact_easy_phase.py`, `receding_exact_beam.py`, `receding_certified_beam.py`, `plan_exact_chunks.py`, `certified_fast_tail.py` | 근사 후보 탐색을 정확 재생/구간 인증과 연결 |
| 중심·주기 구조 | `certified_center_bottleneck.py`, `certified_center_resonance.py`, `certified_center_pulse_cover.py`, `certified_center_phase_fiber.py`, `parametric_cycle_predecessor.py` | `q=360k` 중심의 안전 띠·공명·주기류·정수 위치 조건 |
| 이력·귀납 표현 | `certified_history_residue_lift.py`, `certified_integer_fiber_cover.py`, `certified_center_history_strip.py`, `certified_checkpoint_history_restart.py`, `certified_restart_residue_growth.py` | 이력 잔여·정수 섬유·실제 검증 끝점에서의 재시작 |
| 반례·불가능 조건 | `certified_origin_inaccessibility.py`, `certified_delayed_trap_family.py`, `certified_log_horizon_counterexample.py`, `certified_adaptive_depth_obstruction.py`, `certified_grid_alias_obstruction.py`, `certified_resonant_dead_box.py`, `certified_dead_box_history_filter.py` | 특정 도달점·보편 제어·단순 귀납 전략의 한계를 인증 |
| 유한 소멸·전이 | `certified_outer_reachability.py`, `certified_reached_point_extinction.py`, `certified_reached_cycle_transfer.py` | 지정 출발 집합/점과 지정 지평선의 소멸 또는 주기 전이 |
| 실제 도달 분기 | `audit_reached_center_phase.py`, `search_reached_center_phase_pair.py`, `search_local_center_phase_pair.py`, `verify_reached_center_phase_pair.py`, `verify_local_center_phase_fork.py` | 원래 시작점과 연결된 중심 위상 분기를 탐색하고 독립 재생 |
| q=1080 표현 | `compact_q1080_reachability.py`, `search_q1080_suffix_strips.py`, `verify_q1080_intersection.py`, `verify_q1080_four_strips.py` | 특정 중심의 도달 표현과 안전 띠 검증 |
| 무인 확장 운영 | `run_certified_cycle_expansion.py`, `unattended_survival_expansion.py`, `survival_expansion.ps1` | 유한 인증 주기를 잇고 실행 상태·재개점·중지 상태를 관리 |

관련 파일의 전체 이름과 정의는 [FILE_CATALOG.md](FILE_CATALOG.md)에 있다. `certified_`는 기능 영역이지 결과가 모두 같은 범위로 증명됐다는 표시가 아니다.

`PROJECT_HISTORY.md`는 현재 97개 장까지 누적되어 있다. 루트 `README.md`는 더 이른 유한 경로 요약을 포함하므로 최신 연구 안내의 단일 기준으로 쓰기 어렵다. 기록·수식 모델·실제 엔진·상태 주입·원래 시작점 연결·유한 인증·무한 귀납의 구분은 문서 개편 후에도 유지해야 한다.

### D. 공통 강화학습

`RL/train.py`는 별도 trainer가 아니라 `RL/train_pqn.py`의 `main()`을 호출하는 얇은 진입점이다. `train_pqn.py`는 이름과 달리 PQN과 PPO, 세 게임, 평가·저장·resume·로깅·선택적 진단을 모두 연결한다. 현재 **923줄**이며 재구성의 중심 대상이다.

```mermaid
flowchart TD
    CLI[RL.train] --> T[RL.train_pqn]
    CFG[RL.config / EnvConfig·PQNConfig·PPOConfig] --> T
    T --> PQN[agent.py + model.py]
    T --> PPO[ppo_agent.py + ppo_model.py]
    T --> ST[env.py + physics.py / 황새]
    T --> SG[struggling.py + assets / 고군분투]
    T --> QW[qwop.py / 환경 선택]
    QW --> CH[qwop_chrome.py]
    QW --> MP[qwop_multiprocess.py]
    QW --> OLD[qwop_fast.py / Node 참조 환경]
    T --> DIAG[optimizers / plasticity / sigreg / diagnostics]
    T --> TB[tensorboard_logging / training_summary]
    T --> OUT[RL/results/game/run]
```

| 파일 | 역할 |
|---|---|
| `RL/config.py` | `PQNConfig`, `PPOConfig`, `EnvConfig`, 기본값과 조합 유효성 검사 |
| `RL/agent.py`, `RL/model.py` | PQN rollout, Q(lambda) update, MLP |
| `RL/ppo_agent.py`, `RL/ppo_model.py` | PPO rollout·GAE·clipped update와 모델, 기존 모델 로딩 호환 |
| `RL/sac.py` | SAC-discrete 학습 수식과 agent. 공통 PQN/PPO CLI 외 별도 runner에서 사용 |
| `RL/fast_offpolicy.py`, `RL/flash_layers.py`, `RL/flash_distribution.py` | FlashSAC-discrete / FastTD3-keys 연구 변형과 가져온 구성요소 |
| `RL/optimizers.py` | AdamW·Adam·PSGD Kron 선택과 Windows eager 구현 연결 |
| `RL/plasticity.py`, `RL/ppo_diagnostics.py`, `RL/sigreg.py` | rollout 표본 기반 진단, PPO loss-gradient 진단, 선택적 표현 정규화 |
| `RL/ppo_complete_episodes.py` | 유한 QWOP task의 첫 완전 에피소드 수집 |
| `RL/tensorboard_logging.py`, `RL/training_summary.py` | 게임·알고리즘별 지표와 초기 실제 모델·해결된 설정 표시 |
| `RL/evaluate_checkpoint.py` | checkpoint에 저장된 게임/환경 설정으로 평가 |
| `RL/plot_results.py` | TensorBoard 결과의 독립 그림 생성 |
| `RL/play_game.py`, `RL/verify_game.py` | 황새 학습 정책을 실제 SWF 상태와 연결하고 검증 |
| `RL/migrate_results.py`, `RL/migrate_tensorboard.py` | 과거 결과 구조와 CSV를 이관하는 별도 작업 도구 |

현재 `PQNConfig.layer_norm=True`, `PPOConfig.layer_norm=False`다. 환경과 알고리즘 설정 분리 과정에서도 이 차이를 유지해야 한다. `EnvConfig`는 게임별 차원뿐 아니라 QWOP backend·worker·보상 모드·time horizon 조합까지 검증한다.

### E. 고군분투

| 파일 | 역할 |
|---|---|
| `RL/struggling.py` | 일반 모드 배치 MDP. 지형 생성·캐릭터·로프·종료와 평가 |
| `RL/assets/struggling.json` | SWF에서 추출한 게임/맵 자료 |
| `RL/struggling_score.py`, `RL/assets/struggling_score.json` | 별도 점수·코인 판정 자료와 계산 |
| `RL/extract_struggling_score.py` | 추출 원본에서 점수 관련 템플릿/충돌 표식 export |
| `RL/probe_struggling.py`, `RL/verify_struggling.py` | 별도 SWF 계측과 수식 전이 대조 |
| `RL/replay_struggling.py`, `RL/report_struggling.py` | 성공 평가 episode의 엔진 재생, 미사용 맵 seed 평가·보고 |
| `RL/STRUGGLING_MDP.md` | 관측 인덱스·입력 이벤트·프레임 순서·보상·종료 정의 |

점수 측정과 학습 목표/관측은 별도 책임이다. 고군분투 관측 축소나 보상 변경은 폴더 재구성에 포함되는 자동 정리가 아니다.

### F. QWOP: 런타임·보상·실험·운영 분리

| 구분 | 파일 | 역할 |
|---|---|---|
| 환경 선택·평가 | `qwop.py` | 설정에 따라 backend를 선택하고 공통 평가 수행 |
| 원본 식별·다운로드 | `qwop_source.py`, `fetch_qwop.py`, `assets/qwop/provenance.json` | 원본/자산 hash와 출처 관리 |
| Chrome 환경 | `qwop_chrome.py`, `qwop_chrome_runtime.py` | 설치 Chrome의 원본 Math/Box2D로 배치 실행. 경량 런타임 분리 |
| 병렬 실행 | `qwop_multiprocess.py`, `qwop_process_runner.py`, `qwop_worker.js`, `qwop_worker_pool.js` | physics subprocess/shared memory 또는 browser worker |
| 이전·비교 backend | `qwop_fast.py`, `qwop_fast.js`, `qwop_engine.cjs` | embedded V8/Node 경로. `qwop_fast.js`는 Chrome 경로에서도 사용하는 어댑터이므로 파일명만 보고 제외할 수 없음 |
| 공통 프레임 보상 | `qwop_reward.js` | completion-time 또는 progress 보상 계산 |
| 보상/task wrapper | `qwop_completion_distance.py`, `qwop_bounded_progress.py`, `qwop_completion_priority.py`, `qwop_landing_dense.py`, `qwop_curriculum.py`, `qwop_repeat.py` | 목표별 episode 보상·curriculum·입력 반복. 서로 다른 실험 조건 |
| 학습 runner | `qwop_pqn_study.py`, `qwop_ablation.py`, `qwop_sac.py`, `qwop_fast_offpolicy.py` | PQN/PPO/SAC/변형 알고리즘의 보호된 실험 |
| 정책 탐색·전이 | `qwop_search_core.py`, `qwop_parameter_search.py`, `qwop_population_eval.py`, `qwop_transfer.py` | ES·후보 정책 평가·완료 모델 전이/값 calibration |
| 분석 | `qwop_campaign_report.py`, `qwop_policy_divergence.py`, `qwop_td3_diagnostic.py`, `audit_qwop_best_browser.py` | 실험 비교, 정책 차이, 실제 브라우저 정책 추적 |
| 실행 운영 | `qwop_study_launch.py`, `qwop_scheduled_entry.ps1`, `qwop_sequential_queue.py` | Windows Job/스케줄 작업/순차 큐와 실행 수명주기 |
| 자원 진단 | `resource_audit.py`, `git_query_guard.py` | 프로세스 조사와 특정 Codex 하위 read-only Git query 제한 |

`qwop_ablation.py` 안의 `MemoryGate`, JSON read/write 등은 여러 실험 runner가 재사용한다. 현재 ablation 파일이 실험 구현과 공통 운영 유틸리티를 함께 가진다. 이 기능을 공통 runtime으로 분리하면 실험끼리의 의존성을 줄일 수 있다.

`qwop_env.json`, `qwop_completion_time_env.json`, `qwop_curriculum_env.json`, `approved_env.json`은 서로 다른 설정이다. 특히 조사 시점 `qwop_env.json`은 `completion_distance`를 선택한다. QWOP 최초 README 설명을 현재 모든 실행의 보상이라고 일반화하면 안 된다.

## 4. 데이터와 보존 자료의 구분

### 측정·인증 결과

`measurements/infinite_survival/`는 **1,092개 파일, 약 218.55GiB**로 전체 용량의 대부분을 차지한다. 가장 큰 파일들은 무인 확장의 `q54360_*`, `q54000_*` 정확 결과 JSON이며 각각 약 600MB다. 일반적인 텍스트 로그 저장 공간과 성격이 다르다.

| 위치/이름 계열 | 보존 의미 |
|---|---|
| `infinite_survival/` | 정확 행동열·큰 정수 끝점·주기 manifest·독립 검증 보고서·실행 재개 상태 |
| `external_planner/`, `online_stable_engine/`, `rotation_probe/`, `q720_checkpoint/` | 실제 엔진/통신/래핑/주입 checkpoint 검증 자료 |
| `external_continuation_model/`, `adaptive_recovery_model/`, `viability/`, `vulnerable_bridge/` | 모델 탐색·계속 실행·취약 창 실험 |
| `manual_from_start/`, `from_start_2_1m/`, `playthrough_videos/` | 원래 시작점 실행·녹화와 플레이 기록 |
| `gogunbuntu_analysis/`, `struggling_probe*/`, `struggling_mdp_audit_*/`, `struggling_score_validation_*/` | 고군분투 추출·전이 순서·지형·점수 검증 |
| `qwop_analysis/`, `qwop_fidelity_*/`, `qwop_runtime_diagnosis_*/`, `qwop_timing_*/` | QWOP 원본 분석과 runtime fidelity·속도 진단 |
| `qwop_*ablation*`, `pqn_*`, `flashsac_*`, `fasttd3_*` 등 | 실험 manifest·순차 큐·기동/감독 상태·보호 로깅·비교 보고 |
| `device_benchmark*`, `ppo_pqn_timing_*`, `fast_offpolicy_profile_*` | 성능 계측 자료 |

전체 하위 폴더를 [FOLDER_INDEX.md](FOLDER_INDEX.md)에 정리했다. 새 구조에서 계열별로 이름을 바꾸더라도 기존 JSON의 source path, manifest, hash, 재개 파일 연결을 먼저 조사해야 한다. 기존 인증 파일을 재작성하면 해시 기반 증거 연결이 달라질 수 있다.

### 학습 결과와 frozen source

`RL/results/`에는 `walk-the-stork`, `struggling`, `qwop` 게임별 run이 있다. QWOP 하위만 **7,929개 파일**이며, 상당 부분은 `run_support/source/`에 들어 있는 실행 당시 소스 사본이다.

전체 목록에서 frozen run source 분류는 **6,569개 파일**이다. 현재 개발 소스와 이름이 같아도 해당 run의 재현성 자료다. 현재 코드 수정 내용을 이 사본에 일괄 적용하면 실행 당시 소스를 잃는다. 파일 수가 많다는 이유로 독립적인 기능 모듈 수로 세어서도 안 된다.

`RL/results`는 checkpoint/TensorBoard/evaluation, `measurements`는 운영/검증/비교 자료를 담는 경향이 있지만 일부 실험의 정보는 양쪽에 걸쳐 있다. 재구성안에서는 하나의 run ID로 서로 연결하고, 실제 이동은 manifest와 경로 계약을 검증한 뒤 별도 수행하는 편이 좋다.

### 참고 구현·원본·임시 파일

- `RL/reference/`: Danmaku-RL·CleanRL·FlashSAC·FastTD3 참고 코드, 고정 commit 정보와 라이선스. 현재 수정하는 구현과 구분해야 한다.
- `RL/assets/qwop/`: 다운로드한 원본 게임과 자산. `.gitignore`는 원본 JS/parcel을 배포 대상에서 제외한다.
- `emulator/`: 원본/변형 SWF와 Ruffle 실행 파일. 빌드 metadata와 원본 백업을 함께 보존해야 한다.
- `tmp/`: 실제로는 `prepare_qwop_*.py` 같은 실험 준비 코드도 있다. 전체를 재생성 가능한 캐시로 취급하면 안 된다. 약 209MiB는 `score_validation_tools/`의 FFDec/Java 도구다.
- `.proof-deps/`, `__pycache__/`: 설치 의존성과 실행 캐시. 코드·실험 증거와 별도 영역으로 다룬다.

## 5. 구조 개편에서 먼저 해결할 문제

| 문제 | 현재 근거 | 개편 방향 |
|---|---|---|
| 루트가 네 역할을 동시에 가짐 | 174개 Python과 27개 Markdown, 테스트·실제 엔진·수학 연구 혼재 | legacy / control / certification / experiments / docs 분리 |
| 공통 trainer 이름과 책임이 불일치 | `train_pqn.py`가 PQN/PPO·세 게임·저장·평가·resume를 연결 | CLI, trainer, evaluator, persistence로 나누고 기존 `RL.train` 진입점은 호환 |
| 설정 결합 | `RL/config.py`의 세 dataclass에 게임·알고리즘·실험 조합 검사 집중 | 공통 학습 설정 + 게임별 task/backend 설정, 명시적 resolved config |
| 같은 파일명으로 다른 환경 존재 | 루트와 `RL/`의 `env.py`, `config.py` | 명시적 package import와 게임/legacy 이름 구분 |
| 모델 세대 차이가 파일명에 안 드러남 | `survival_model.py`는 wrap 없음, 최신 제어/`RL/physics.py`는 wrap 있음 | 세대·물리 계약 표시, 검증 전 자동 통합 금지 |
| 게임별 코드와 실험 운영 혼재 | 수십 개 `qwop_*` 파일, ablation의 MemoryGate를 다른 runner가 import | 게임 runtime/reward와 campaign/runner/runtime 운영 분리 |
| Python 외 경로 연결이 많음 | AS 읽기, JS runtime 로딩, SWF 빌드, BAT/PowerShell `PSScriptRoot` | resource resolver + 프로젝트 root 기준 경로와 계약 테스트 |
| 파일 위치가 출처/재개 계약 | `__file__` 기준 경로, 저장된 `source_root`·절대 경로, 인증 manifest/hash | 현재 결과를 불변 자료로 두고 새 코드에 legacy path 해석 제공 |
| 참고 코드·실행 소스 사본이 개발 소스처럼 보임 | `reference/`, `run_support/source/` | third-party와 frozen snapshot 명시, 일반 검색 범위 분리 |
| 핵심 실험 준비 코드가 tmp에 존재 | `prepare_qwop_*`, audit·benchmark 스크립트 | reusable이면 experiments/tools로, 일회성은 run 자료로 분류 |
| 의존성 정의가 분산 | `environment.yml`, `RL/requirements.txt`, `requirements-kron.txt` | core / Windows engine / QWOP / certification / optional optimizer 구분 |
| 문서의 갱신 시점이 다름 | 루트 README, 97장 누적 history, `LOGGING_INVENTORY.md`의 과거 CSV 안내 | 시작 문서 + 현재 계약 + history/archive 구분 |
| 데이터 ignore 정책이 부분적 | `/RL/results/`와 일부 measurements 패턴만 제외 | 증거로 관리할 작은 manifest와 대형 local payload 정책 명시 |

정적 내부 import에서 재사용 중심은 `RL/config.py`, `RL/qwop.py`, `RL/qwop_ablation.py`, `RL/model.py`, `RL/train_pqn.py`, `exact_integer_walk.py`, `certified_markov.py`다. 숫자는 코드·실험/참고 영역을 포함한 정적 import 문장 집계이며 동적 호출 빈도나 변경 위험 점수가 아니다.

## 6. 제안하는 목표 구조

```text
RL-walk-the-stork/
├── README.md
├── pyproject.toml                  설치·패키지·테스트 설정, 아직 없음
├── configs/
│   ├── training/                   PQN/PPO/SAC 공통 설정
│   ├── games/                      stork / struggling / qwop task와 backend
│   └── experiments/                실행 조건의 명시적 조합
├── src/storklab/
│   ├── games/
│   │   ├── stork/                  현재 RL/env.py·physics.py
│   │   ├── struggling/             게임 전이·맵 자료 interface·점수
│   │   └── qwop/                   환경 factory·Chrome/Node/embedded·reward wrapper
│   ├── algorithms/                 pqn / ppo / sac / fast_offpolicy
│   ├── training/                   trainer·rollout·평가·진단·optimizer·logging·checkpoint
│   ├── config/                     구조화 설정과 유효성 검사
│   ├── control/                    황새 MPC·비동기 planner
│   ├── certification/              정확 산술·집합 표현·인증기
│   ├── engine/                     Ruffle·화면/키보드 adapter
│   └── runtime/                    subprocess·Windows Job·memory gate·수명주기
├── experiments/
│   ├── stork/                      정확 경로/귀납 탐색과 분석 CLI
│   ├── struggling/                 평가·replay·실측 campaign
│   └── qwop/                       study·ablation·search·queue·report
├── tools/                          구조 조사·추출·빌드·벤치마크·이관
├── scripts/windows/                BAT / PowerShell 실행 래퍼
├── assets/                         게임/ActionScript/관측 자산, 출처·라이선스 포함
├── third_party/                    현재 reference 원문과 고정 출처
├── legacy/visual_control/          초기 화면 기반 DDPG/PD
├── tests/                          unit / integration, 게임·영역별 하위 구분
├── docs/
│   ├── architecture/               이번 조사
│   ├── games/                      MDP와 실제 전이 계약
│   ├── control/                    실제 엔진 제어/실행 문서
│   ├── certification/              정리·반례·증명 범위
│   └── history/                    누적 연구 이력과 과거 설계
└── artifacts/                      신규 run·계측·인증 결과의 목표 저장 영역
```

`storklab`은 예시 패키지 이름이다. 위 구조에서 algorithms와 games는 실험 runner를 import하지 않고, experiments가 공통 기능을 조합하도록 한다. 게임의 `StepBatch` 같은 공통 반환 계약은 특정 황새 `env.py`에 의존하지 않는 위치로 옮기는 편이 좋다.

**기존 `measurements/`와 `RL/results/`를 곧바로 `artifacts/`로 이동하는 제안은 아니다.** 초기 코드 개편은 기존 데이터 경로와 frozen source를 보존한 채 진행하고, 신규 결과 저장 계약이 안정되면 선택적 이관을 수행한다. 파일별 목적지 후보는 [FILE_CATALOG.md](FILE_CATALOG.md)에 별도로 붙였다.

## 7. 구현 순서와 검증 기준

1. **변경 기준 고정:** 현재 목록·경로 참조·해시를 기준으로 하고, 필요하면 별도 변경 이력 관리부터 구성한다. 실행 중 worker/queue와 scheduled task가 읽는 `source_root`를 확인한다.
2. **문서·도구부터 분리:** 연구 문서를 현재 계약과 history로 나누고, `tmp`의 reusable 준비 코드를 분류한다. 링크와 CLI 예시는 새 위치로 수정한다.
3. **공통 runtime 추출:** `MemoryGate`, JSON 기록·원자 교체, process 수명주기 등을 실험 구현에서 분리한다. worker가 torch를 import하지 않는 경량 경계를 유지한다.
4. **설정·게임 factory·반환 계약 분리:** 게임별 EnvConfig 검사와 환경 생성, `StepBatch`를 분리한다. 저장된 checkpoint/config의 옛 키를 읽는 호환 범위를 정한다.
5. **trainer 분리:** 기존 `RL.train` 호환 진입점을 둔 채 CLI, rollout/update, 평가, checkpoint, TensorBoard와 진단을 나눈다. PQN/PPO 기본값과 원래 task 목적을 유지한다.
6. **황새 제어·인증 패키지화:** 정확 verifier를 탐색/운영 CLI에서 분리하고 bare import를 명시적 package import로 바꾼다. 역사적 non-wrap 모델과 현재 wrap 물리의 테스트를 분리한다.
7. **결과 경로 이관 검토:** 기존 인증/hash/manifest/source snapshot을 보존할 방법과 run ID 연결을 정한 뒤 별도 수행한다.

검증은 관련 영역별 기존 테스트부터 한다. 루트 52개와 `RL/` 36개 `test_*.py`를 한 번에 같은 import 경로로 모으면 동명 `env/config` 충돌 위험이 있어, 현재 상태에서는 루트와 패키지 테스트를 분리한다. 실제 게임 실행은 pure unit test와 별도 integration 경로로 관리한다.

개편 후에는 최소한 `RL.train` CLI 설정 해결, 기존 checkpoint의 game/env 설정 로딩, 동일 행동열의 황새 wrap 전이, 고군분투 입력 event/맵/점수 계약, QWOP 원본 hash·7500-frame task·termination/truncation·runtime 종료, 정확 인증 재생과 manifest 연결을 확인한다. 폴더 변경만으로 보상·관측·LayerNorm·learning rate·행동 코딩을 바꾸지 않는다.

이번 조사에서는 학습이나 게임을 새로 실행하지 않았다. 조사 시점 프로세스 목록에는 Python/Ruffle 실행이 나타나지 않았지만 예약 작업이나 이후 자동 기동까지 조사한 결과는 아니다.

## 8. 재조사 방법

프로젝트 루트에서 아래 명령은 코드 import/학습/게임 실행 없이 목록과 부록만 갱신한다. 본 문서의 수동 해석은 자동으로 덮어쓰지 않는다.

```powershell
python tools/project_inventory.py
```

Python 3.10 이상과 표준 라이브러리만 필요하다. 분석 스크립트는 기존 파일을 읽고 `docs/architecture/`의 JSON·부록 Markdown만 쓴다. 열람 제외·오류·정적 import 후보의 한계는 inventory에서 확인할 수 있다.
