# 회전각 정규화 반영 버전

실제 엔진 진단에서 확인한 `angle % 360`과 ±180도 정규화를
예측의 **매 단계 및 대체 행동 선택**에 반영했습니다. 각속도는 정규화하지 않습니다.
12프레임/32후보와 기존 점수 기준은 그대로 두어 변경 범위를 제한했습니다.
원본 게임과 기존 제어 SWF는 보존했습니다. 이 버전의 실제 플레이 성능은 아직 미측정입니다.

아래 명령은 프로젝트 폴더의 `walk-the-stork` Anaconda 환경에서 사용합니다.

## 1. 먼저 짧은 실제 엔진 테스트

```powershell
python launch_logged_autopilot.py --swf emulator/bird_feedback_beam_wrap_resume.swf
```

Space로 준비하고 시작 안내 후 다시 Space를 누릅니다.
이전 로그의 87,369번째 업데이트 직전 각도·속도·난이도·거리 상태를 주입합니다.
첫 행동은 세 후보 중 유일하게 다음 각도가 안전한 무입력(0)이 예상됩니다.
이후는 정규화를 반영한 피드백 제어로 최대 300프레임 진행합니다.
사망하거나 300프레임을 마치면 자동 종료합니다. 최소 약 10초이나 연산/프레임 속도에 따라 더 걸릴 수 있습니다.
정상 완료의 마지막 표시는 `yes,87668`, 조기 사망은 `no,<프레임>`입니다.
300프레임 생존은 그 구간의 제어 성공일 뿐 이후 생존 보장은 아닙니다.

새 로그는 `measurements/runs/<실행시각>/`에 저장됩니다.
`run.json`의 `run_kind`와 `resume_diagnostic`에 주입 상태 시험임을 기록합니다.
분석기도 이 시험을 거리 기록으로 인정하지 않습니다. 원래 스프라이트 애니메이션 위상까지
복원한 것은 아니므로 엄밀한 전체 게임 체크포인트 복원도 아닙니다.

## 2. 처음부터 실제 플레이

짧은 시험 결과를 먼저 확인한 뒤 실행합니다.

```powershell
python launch_logged_autopilot.py --swf emulator/bird_feedback_beam_wrap.swf
```

동일하게 Space 두 단계로 시작합니다. 게임 오버 후 창을 닫아주세요.
이 로그로만 처음부터 실제 도달한 거리를 평가합니다.

## 3. 정규화를 반영한 모델 경로 탐색 — 별도 선택 실행

```powershell
python search_survival_path.py --width 2048 --target 200000 --margin 1 --arithmetic swf --prefix-frames 60000 --cell-size 1 --wrap-rotation
```

결과 이름에 `_wrap`이 붙으므로 이전 탐색 결과를 덮어쓰지 않습니다.
초반 60,000프레임의 정책은 이전과 같으며 이후 경로 후보에 정규화를 적용합니다.
이것은 실제 제어기의 성능 예측이나 게임 최대거리 증명이 아닙니다.

## 재빌드

```powershell
python build_feedback_autopilot.py --wrap-rotation
python build_feedback_autopilot.py --wrap-rotation --resume-log measurements/runs/20260920_221551_687647/states.csv
```

기존 `run_feedback_test.bat`은 비교용 구버전을 실행합니다. 이번 시험에는 위 새 명령을 사용하세요.
