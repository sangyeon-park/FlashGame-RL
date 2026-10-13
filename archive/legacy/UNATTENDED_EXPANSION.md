# 모델 호출 없는 생존 범위 자동 확장

PowerShell에서 프로젝트 디렉터리로 이동한 뒤 실행한다.

```powershell
.\survival_expansion.ps1 start    # 백그라운드에서 계속 확장
.\survival_expansion.ps1 status   # 현재 단계, 검증 완료 프레임, PID 확인
.\survival_expansion.ps1 stop     # 현재 주기 전체를 검산한 뒤 중지
.\survival_expansion.ps1 resume   # 마지막 검증 완료 지점에서 다시 시작
```

실행 정책으로 스크립트 실행이 막히면 다음 형식을 사용한다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\survival_expansion.ps1 status
```

이 명령들은 로컬 Python만 실행한다. 모델/API 호출, Codex 예약 작업,
자동 메시지 전송을 하지 않는다. Codex가 반복 확인할 필요가 없다.
백그라운드 프로세스는 실행한 터미널과 대화가 끝나도 계속 계산한다.
컴퓨터 종료·재부팅 후에는 `resume`을 실행해야 한다.

## 무엇을 자동화하는가

다음 취약 구간과 쉬운 구간을 연결하며 목표를 매번 180,000프레임씩
늘린다. 기존 적응 탐색은 막힐 때 폭을 32에서 256으로 넓히고,
중심 연결은 폭 1,500으로 탐색한다. 각 새 주기의 180,000수를
정확 정수 구간 검사와 정확 종점 재계산으로 검산한 뒤에만 다음
주기의 기준으로 채택한다. 계산 정밀도도 목표 프레임에 따라 증가한다.
`-Cycles 2`처럼 주기 수를 지정할 수도 있다. 기본값은 제한 없음이다.

무한 생존이나 원래 시작점의 **모든 행동열**이 실패한다는 증명은
별도 문제다. 탐색이 막히면 `unresolved`, 예외가 발생하면 `error`를
저장하고 중지한다. 이 상태를 보편적 생존 불가능으로 판정하지 않는다.
실패 지점에서 무제한 폭 확대나 다른 과거 분기로의 자동 복구는 하지 않는다.

## 저장과 재개

`measurements/infinite_survival/unattended/latest_run.json`이 최근 실행
디렉터리를 가리킨다. 각 실행 디렉터리에 다음 파일을 저장한다.

- `config.json`: 기준 인증서 경로, SHA-256, 시작 프레임.
- `worker.json`: PID, 프로세스 생성 시각 식별자, 실행/종료/오류 상태.
- `progress.json`: 진행 단계와 마지막 주기 검증 완료 지점.
- `stdout.log`, `stderr.log`: 진행 로그와 오류 상세.
- `q*_cycle.json`, `q*_*.json`: 주기 검산 결과와 단계 인증서.
- `stop.request`: 주기 경계에서의 중지 요청.

`start`와 `resume`은 기존 실행이 있으면 마지막 검증 완료 지점을
선택한다. 최초 실행은 `cycle_expansion/progress.json`에서 시작한다.
재개 시 전체 주기 검산 기록과 인증서 해시를 확인하고, 새 디렉터리에
이어 쓴다. 중간까지 계산한 주기는 마지막 검증 완료 지점부터 다시
계산한다. 기존 결과는 보존한다. 중복 실행은 프로세스 확인과 OS
파일 잠금으로 차단한다. 상태 명령은 PID 재사용도 구별한다.

다른 출처를 명시하려면 `-SourceProgress <progress.json 경로>`,
Python 환경을 바꾸려면 `-Python <python.exe 경로>`를 사용한다.
Python 환경에는 현재 정확 계산기가 사용하는 `gmpy2`가 필요하다.
