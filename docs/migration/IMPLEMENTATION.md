# FlashGame-RL 구현 결과

검증일: 2026-10-13. 실제 디렉터리 <repo>의 이름은 유지했다.

## 구조

games, envs, models, algorithms, training, runtime, configs, experiments, tools, tests, docs, third_party, archive, runs로 역할을 분리했다. 루트는 README, pyproject와 Git 설정만 남는다. 대형 measurements와 설치/실행 캐시는 현 위치에 보존한다.

게임 물리와 관측·보상·episode 처리를 분리하고, 같은 배치 구현을 Gymnasium Env, Gymnasium VectorEnv와 Torch-native batch API가 공유한다. 모델은 task 출력 변환을 주입받고, 다섯 알고리즘은 모델 factory에서 초기 네트워크를 주입받는다. 기존 state_dict 키와 초기화 순서를 유지했다. CLI·평가·checkpoint·metrics를 학습 루프에서 분리했다.

## 수치·실행 검증

- 황새·고군분투·QWOP 각각 고정 행동열 400프레임의 관측·보상·종료·episode 지표가 기존 구현과 정확히 일치했다.
- PQN, PPO, SAC, FlashSAC-discrete, FastTD3-keys의 초기 policy/model state_dict가 기존 구현과 정확히 일치했다.
- 같은 과정에서 이전/현재 코드를 번갈아 5회 측정했다. 현재/이전 환경 step 중앙값 비율은 황새 1.024, 고군분투 0.999, QWOP 0.937이었다. 지정 CPU·배치·warmup 조건의 결과이며 학습 전체 속도의 일반화된 주장이나 알고리즘 성능 순위가 아니다.
- 지원하는 아홉 조합에서 public CLI로 짧은 학습·저장·평가를 실행했다. 작은 명시적 설정으로 16스텝을 수집한 기능 검증이며 모델 학습 성능 실험이 아니다.
- 세 게임의 기존 실제 checkpoint를 strict load하고 새 환경 관측에서 유한 policy 출력을 확인했다.
- 저장된 PPO 설정을 CLI가 추론해 복사한 run에서 16→24스텝 resume를 검증했다.
- 전체 테스트 결과는 [tests.json](validation/tests.json), 상세 로그는 validation/tests.log에 기록한다. Gymnasium checker, 종료 관측/소유권, seed, 활성 mask, CPU/CUDA 학습 수식, optimizer, 진단과 resume 등을 포함한다.

상세 비교는 [baseline_comparison](baseline_comparison.json), [아홉 조합 실행](validation/smoke/report.json), [체크포인트](validation/legacy_checkpoints.json), [CLI resume](validation/resume_cli.json)에 있다.

## 파일 보존과 경로

manifest(`docs/migration/manifest.json`, Git 제외 로컬 파일)의 원본 356개 SHA-256과 결과 파일 8,063개 SHA-256을 이관 후 다시 대조했다. 모두 일치했다. measurements 3,014개 파일은 크기와 수정 시각이 유지되는 것을 확인했다. 대형 측정 JSON 전체를 재해시하거나 재검증한 결과는 아니다.

기존 RL/results 전체를 runs로 이동하고 옛 위치에 directory junction을 만들었다. run 내부 frozen source는 그대로다. 옛 RL 실행 명령은 제공하지 않는다. 보존 결과는 [file_integrity](validation/file_integrity.json)에 있다.

## 설치와 배포

기존 Conda 환경에 Gymnasium 1.4.0과 editable FlashGame-RL을 설치했다. 기존 Torch 2.7.1+cu126과 NumPy 1.24.4는 변경하지 않았다. wheel은 archive·runs·measurements와 다운로드 QWOP 자산을 제외하며, checkout을 쓰지 않는 별도 프로세스에서 추출한 wheel의 환경 API도 확인했다.

Transformer, pixel 관측, 새로운 renderer, replay 알고리즘 resume를 추가하지 않았다. 기존 task와 hyperparameter를 유지했으며, QWOP의 공개 유한-task timeout은 Gymnasium terminal 의미로 표현한다. 오래된 구조 분석과 연구 자료는 역사 기록으로 보존한다.
