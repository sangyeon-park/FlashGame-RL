# CLOP 힙 누수 수정과 C: 사용량 조사 — 2026-10-30

## 수정

CPU direct backend의 에피소드 폐기에 메모리 누수가 있었다. Space.clear()는 물리 세계에서 객체를 분리하지만 Nape의 전역 CbType.ANY_BODY/ANY_SHAPE/ANY_CONSTRAINT 등록부가 강한 참조를 유지했다. 복제 후 버리는 PhysicsData 지형 템플릿과, cbTypes 목록만 이미 비어 있는 Space 내부 body도 남았다.

현재 direct_scene.cjs는 Scene 생성 중 추가한 등록을 소유 목록으로 기록하고, dispose 시 Space를 clear한 뒤 해당 Scene의 등록만 제거한다. 다른 살아 있는 환경의 등록은 보존하며 이중 dispose도 허용한다. 힙 한도, 물리 수식, 관측, 보상, learner는 바꾸지 않았다.

## 검증

- 동결된 기존 코드: 생성·step·폐기 1회→41회에서 GC 후 힙 21.04→295.79 MiB. reset당 약 6.87 MiB가 남았다.
- 수정 코드: 8개 환경을 유지하며 Node 힙 상한 256 MiB에서 2,000회 reset, 4,000프레임 완료. GC 후 힙 약 77~78 MiB, 모두 폐기한 뒤 26.65 MiB. 전역 등록 개수는 시작 상태 0으로 복귀했다.
- 매 reset마다 다른 살아 있는 환경의 등록 개수를 보존하는지 검사했다.
- 원본 Ruffle 저장 궤적의 1,920관측 전이와 2,048관측·통계 전이가 float32로 일치했다.
- unittest 9건 실행(전용 CUDA 2건 제외). CUDA controller의 CPU 대조·reset·inactive 검사도 별도로 통과했다.

근거: measurements/clop_heap_fix_20261030/의 before.json, lifetime.json, parity.json, tests.log, hybrid_test.log. 실패했던 worker의 추정 reset 횟수보다 많은 재생성 검사이며, 모든 장시간 상태에 대한 메모리 상한 증명은 아니다.

## C: 조사

학습 시간대 2026-10-30 01:45~04:10(Asia/Seoul)를 기준으로 현재 사용자 폴더, ProgramData, Windows Temp, SoftwareDistribution Download를 검사했다. 693,618개 파일 메타데이터를 조사했다. 접근 불가 등 267건과 reparse point는 제외했다. C: 전체의 완전한 과거 차분은 아니다. 파일 삭제나 OS 설정 변경은 하지 않았다.

- CLOP 장애 worker stderr: 1,086 bytes. 나머지 해당 worker 로그는 0 bytes. 10GB 힙 덤프는 발견되지 않았다.
- 현재 Temp 전체: 약 284 MiB. 학습 시간대에 생성/수정된 Temp 파일 크기 합계: 약 10.1 MiB.
- 검사 범위의 학습 시간대 최대 파일: Codex thread_history DB의 현재 크기 약 161.6 MiB. 현재 전체 크기이므로 그 시간대의 증가량과 같지는 않다.
- pagefile.sys: 14,058 MiB(약 13.73 GiB). 현재 설정 InitialSize도 14,058 MiB이며 MaximumSize는 20,000 MiB. 현재 할당은 초기 설정값과 같다. 학습 직전 크기 기록은 없어 학습 때문에 확장됐다고 입증할 수 없다.

학습 로그·덤프가 C:를 10GB 채웠다는 직접 원인은 확인하지 못했다. RAM 증가에 따른 페이지 파일의 디스크 소비 가능성은 있지만, 이번 현상의 원인으로 단정할 증거는 부족하다. 이미 삭제된 임시 파일, 접근 불가 영역 및 조사 대상 밖의 변화 역시 이 검사로 복원할 수 없다.

원본 run·체크포인트·동결 소스는 보존했고 학습을 재시작하지 않았다. 수정은 현재 checkout에 반영했다. 이전 동결 소스를 그대로 재사용하면 수정은 포함되지 않는다.
