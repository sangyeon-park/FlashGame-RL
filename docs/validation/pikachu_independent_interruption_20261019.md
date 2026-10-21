# 좌우 독립 PPO 중단과 실행 분리

2026-10-19. 중단 group: `measurements/pikachu_ppo_independent_20261019_154520`.
마지막 완료 전이는 5,537,792, launcher 마지막 기록은 16:43:59다.
16:49 확인에서 launcher/pipeline PID가 둘 다 사라졌고, 실행 중인 해당 Python/
Node 프로세스가 없었다. status 파일의 running은 종료 전 남은 값이다.
정상 완료·최종 평가·예외 traceback은 없으며 stdout은 554만 전이 진행에서 끊긴다.
best/latest는 3,276,800 전이 checkpoint로 보존한다. 이를 최종 모델로 부르지 않는다.

## 확인한 증거와 한계

- Windows LastBootUpTime은 2026-10-18 02:35로, 이번 중단 중 Windows 재부팅은 없었다.
- 조회한 최근 2시간 System 로그에 shutdown/restart/Resource-Exhaustion 이벤트가 없었고,
  Application 로그에서 Python/Codex crash 이벤트를 찾지 못했다.
- 두 stderr는 0바이트. 마지막 시스템 commit 62.7%, 가용 RAM 23.7GiB,
  학습 job 최고 commit 1.62GiB/제한12GiB였다. 메모리 고갈로 단정할 증거가 없다.
- Codex 새 실행 파일 디렉터리 생성 16:44:14, Codex 프로세스 시작 16:44:26으로
  학습 소실 시점과 겹친다. 앱 갱신에 따른 외부 종료가 유력한 추정이지만,
  직접적인 종료 주체/종료 이벤트까지 관찰한 것은 아니다.
- 실제 Windows job 검사에서 일반 Popen은 KILL_ON_JOB_CLOSE인 실행 job을 상속했다.
  CREATE_BREAKAWAY_FROM_JOB은 내부 job만 벗어나고, 여전히 KILL_ON_JOB_CLOSE인
  바깥 Codex job에 속했다. 이 플래그만으로 앱 생명주기에서 분리되지는 않았다.

원래 실험 파일은 수정하지 않고 `interruption_diagnosis.json`, `goal_progress.json`에
사후 진단과 다음 실행을 기록한다. 소스·모델·설정·로그·checkpoint는 모두 보존한다.

## 다음 실행

`measurements/pikachu_ppo_independent_20261019_165503`.
같은 215개 frozen 소스의 해시가 전부 일치하며 PPO/환경 설정을 바꾸지 않았다.
resume/transfer 없이 fresh seed1. 최대49,971,200 전이는 두 코트 합계다.

로컬 WMI Win32_Process.Create로 hidden supervisor를 한 번 실행했다. 이는 예약 작업,
자동 재시작 서비스 또는 Windows 설정 변경이 아니다. 실제 supervisor에서
`outside_inherited_job=true`를 확인했다. 기존 runtime.study의 workspace mutex와
pipeline12GiB/256프로세스 job 제한은 유지한다. `launcher_ownership.json`,
`dispatch.json`, `launch_wmi_result.json`에 소속과 PID를 기록한다.

WMI는 앱이 주입한 PATH를 상속하지 않아 최초 분리 사전 검증은 Node 경로 부재로
실패했다(`165311` group, 학습 출력 생성 전 exit1). 이 시도도 보존했다.
현재 셸에서 확인한 Node v24.19.0 실행 파일을 새 group/runtime_bin/node.exe에 복사해
SHA256을 manifest에 기록하고 프로세스 환경 FLASHGAME_NODE만 지정했다.
당시 중단 실험의 Node 바이너리 해시는 따로 저장되지 않았으므로 이전 바이너리와의
완전한 동일성까지 주장하지 않는다. Python/JS/PPO/물리 소스와 설정은 동일하다.
사전 검증과 fresh 재시드 확인 뒤 새 학습의 실제 진행을 별도로 확인한다.
