# 기존 프로젝트에서 FlashGame-RL로

프로젝트 디렉터리의 물리적 이름은 유지한다. 신규 실행은 `flashgame-rl`, `python -m flashgame_rl`, `python -m training.train`, `python -m training.evaluate`를 사용한다.

## 원본과 결과

`archive/`와 전체 참고 저장소 `third_party/`는 로컬 보관용이며 GitHub 및 배포
패키지에서 제외한다. 새 clone에는 이 폴더가 없다. 활성 실행과 회귀 테스트에
필요한 최소 원문은 `models/_vendor/`와 `tests/reference/`로 분리했으며,
라이선스·고정 commit은 `algorithms/licenses/`와 [SOURCES.md](SOURCES.md)에 남긴다.
과거 이관 manifest의 archive 경로는 당시 로컬 자료 위치를 뜻한다.

이관 전 원본 소스와 환경 파일은 `archive/legacy`에 보존했다. 파일 경로·크기·SHA-256·새 모듈 대응표와 결과 이동 목록은 `docs/migration/manifest.json`에 있다(3.4MB 자동 생성물이라 Git에는 포함하지 않으며 로컬 checkout에만 남아 있다). 루트의 화면 DDPG·PD·MPC·정확 인증 연구는 활성 benchmark에서 분리한 과거 자료다. 당시 코드 실행 환경을 새 API로 호환하는 작업은 포함하지 않았다.

기존 `RL/results` 전체는 `runs`로 이동한다. 기존 파일 내용과 run 내부의 `run_support/source`는 재작성하지 않는다. 옛 절대 경로는 결과 디렉터리 junction으로 해석된다. 이 연결은 파일 접근용이며 옛 RL 학습 명령을 제공하지 않는다.

대형 `measurements`의 인증 JSON·manifest·재개 상태는 원래 경로와 내용으로 보존한다. 당시의 성능·증명·실제 엔진 결과를 현재 코드의 검증 결과로 재해석하지 않는다. `docs/architecture`는 이관 전 구조 조사다.

## 체크포인트

PQN/PPO·SAC·FlashSAC-discrete·FastTD3-keys의 기존 config와 state_dict 키를 읽는다. 기존 PPO separate 모델은 평가 전용 호환 범위를 유지한다. 관측 스케일과 task 설정은 checkpoint에서 읽는다. 새 기본값으로 과거 정책을 재해석하지 않는다.

PQN/PPO resume는 같은 output 디렉터리에서 완료 rollout 경계의 모델·optimizer·스케줄·학습 상태를 이어간다. CLI는 저장된 설정을 기본값으로 사용하고 명시적 override가 저장 설정과 다르면 거부한다. 과거 checkpoint에 environment/RNG가 없다면 진행 episode를 재시작한다. SAC/Flash/TD3의 resume는 추가하지 않았다.

## 신규 run

기본 저장 위치는 `runs/<game>/<algorithm>_<timestamp>`다. `--output` 외부 경로는 유지한다. config와 해결된 설정, 소스·게임 자산 hash, startup 모델 보고, TensorBoard, checkpoint와 평가가 함께 기록된다. 실험용 frozen source는 현재 package 구조 전체를 복사하며 runs·archive·measurements를 순환 복사하지 않는다.

## 검증 자료

[baseline_comparison.json](migration/baseline_comparison.json)은 이관 전의 고정 행동열 400프레임과 초기 모델 비교, 같은 조건을 번갈아 측정한 환경 성능 결과다. [validation/tests.json](migration/validation/tests.json)과 [validation/smoke/report.json](migration/validation/smoke/report.json)에 테스트·짧은 학습의 실행 결과를 기록한다. 유한 검증이며 모든 상태의 엔진 동등성이나 무한 생존 증명을 뜻하지 않는다.
