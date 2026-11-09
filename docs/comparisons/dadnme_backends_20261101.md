# Dad 'n Me CPU/CUDA 포팅 및 백엔드 비교 (2026-11-01)

원본 AVM1 바이트코드와 물리를 그대로 실행하는 C++ 환경을 완성했다.
`native`는 호스트 DLL, `cuda`는 같은 헤더를 NVRTC로 빌드한 GPU 실행이다.
관측 256차원, 행동 36개(정지 포함 9방향 × A/S 네 조합), action_repeat=2,
보상과 종료 조건은 기존 `env_core.cjs`와 동일하다.

## 구현

- `games/dadnme/native/env.h`: reset, 관측, 보상, 통계와 종료 판정.
- `host.cpp`와 `native_runtime.py`: ctypes C ABI와 환경 슬라이스별 스레드 병렬 실행.
- `native/cuda.cu`와 `cuda_runtime.py`: 환경당 CUDA 스레드 한 개, `--fmad=false`, 128 KiB 호출 스택.
- 타임라인 goto 임시 배열은 환경별 1 MiB scratch 메모리에 보관한다.
- CUDA의 일반 함수는 `__noinline__`을 사용한다. 기본 인라인 빌드는 컴파일러 메모리가 약 9 GB까지 증가하여 중단했다.
  변경 후 첫 빌드/로드/한 환경 초기화는 약 23초에 끝났다.
- Python 작업 스레드는 PyTorch의 primary CUDA context를 명시적으로 연결한다.
  학습 모델이 이미 GPU를 초기화한 상태에서도 환경을 만들 수 있다.
- 문자열은 에피소드 동안 intern되므로 용량을 131,072개/4 MiB로 확보했다.
  기존 16,384개 제한은 제자리 A 공격 11,502번째 스텝에서 소진됐다.
  수정 후 A, S, A+S, 오른쪽+A+S 모두 20,000스텝을 정상 종료했다.
  마지막 조건은 약 49,502개의 문자열을 사용했다.

## 정확성

비교는 허용 오차 없이 float32 비트 패턴으로 수행했다.

| 검증 | 결과 |
|---|---|
| JS ↔ C++ CPU, 봇 10,000스텝 + 랜덤 350스텝 | 관측/보상/통계 완전 일치 |
| JS ↔ CUDA, 봇 3,000스텝 + 랜덤 350스텝 | 관측/보상/통계 완전 일치 |
| 명시적 시드 1, 0xffffffff, 비활성 마스크, 사망/시간제한 및 자동 리셋 | 위 비교에 포함 |
| 프레임별 입력 로그 | JS/CPU/CUDA 동일 |
| Node ↔ C++ CPU PPO, 동일 설정과 81,920 전이 | 최종 모델 가중치 완전 일치 |
| 이번 CPU 에피소드 입력을 Ruffle web 0.6.0에서 재생 | 1,947 trace 프레임 완전 일치 (checkpoint 1 도달) |
| A/S/A+S/오른쪽+A+S 각 20,000스텝 | 엔진 오류 없이 시간제한 종료 |
| 기존 공개 API/학습 수명/CLI 검사 | unittest 23개 통과 |
| Dad 전용 다중 워커/seed 재설정/자동 리셋 비교 | unittest 1개 통과 |

위 표의 최초 봇 검증은 checkpoint 1까지이며 인계 문서의 기존 엔진 검증은
checkpoint 3까지다. 후속으로 12,288,000전이 PPO 정책의 시드 10002가 실제 엔딩에
도달했고, 그 경로의 후반·최종 보스를 포함한 10,380프레임이 원본 Ruffle과 일치했다.
이는 성공 궤적 하나에 대한 검증이다. 자세한 근거와 영상은
`docs/comparisons/dadnme_clear_video_20261101.md`에 있다.

원본 SWF SHA256: `7c53c5df5da6908d402b3b31f361fd6e96ce5ed621f8b9ce13232df3183788d0`.

## 속도

i5-10400 / GTX 1660 SUPER. 환경 128개, CPU 워커 6개, CUDA 워커 1개.
정해진 랜덤 행동열과 action_repeat=2를 사용했으며 단위는 결정 전이/초다.
워밍업 후 시간만 환경 처리량에 포함한다.

| 백엔드 | 환경 처리량 | PPO 81,920 전이 / 전체 소요시간 |
|---|---:|---:|
| Node (`cpu`) | 2,413/s | 1,358/s (60.33초) |
| C++ CPU (`native`) | 9,382/s | 3,113/s (26.32초) |
| CUDA (`cuda`) | 2,253/s | 965/s (84.90초) |

초기 CUDA 측정 261/s는 다른 GPU 검증과 동시에 실행했으므로 비교에서 제외했다.
표의 환경 처리량은 최종 문자열 용량을 적용하고 모든 백엔드에 같은 128환경 ×
256스텝을 적용한 단독 측정(`final_speed.json`)이다. 짧은 시작 구간의 처리량이며,
보스전 등 전체 게임의 평균 처리량을 보장하지 않는다. PPO 실효 속도는 시작과
마지막 128스텝 평가를 포함하며, CPU/PPO 측정은 문자열 용량 증가 전이다.
짧은 학습에서 필요한 문자열 수는 두 용량 모두 충분하고, 최종 용량의 CPU 환경
처리량은 기존 8,884/s보다 낮아지지 않았다. CUDA PPO에는 최초 컴파일/로딩이
포함돼 있어 장기 학습보다 불리하지만, 환경 처리량도 CPU가 약 4.2배 빠르다.
PQN 시험 학습은 CPU 4,744/s, CUDA 1,302/s였다(각 81,920전이).

따라서 환경은 `native`(C++ CPU, 워커 6개)를 기본값으로 선택했다.
정책/가치 신경망과 최적화는 CUDA GPU에서 실행한다. CUDA 환경은 비교·재현용으로
유지한다. MDP, 물리, 보상은 백엔드 선택으로 달라지지 않는다.

## 재현 및 학습

- `python -m tools.benchmark.verify_dadnme --steps 10000 --output ...`
- `python -m tools.benchmark.verify_dadnme --backend cuda --steps 3000 --output ...`
- `python -m tools.benchmark.verify_dadnme_ruffle --output ...`
- `python -m tools.benchmark.bench_dadnme --backends cpu native cuda --output ...`
- `python -m experiments.dadnme_sequence --prepare --backend native`
- 출력된 manifest로 `python -m experiments.dadnme_sequence --manifest <path>` 실행.

필요하면 `FLASHGAME_NODE`를 Node 실행 파일 경로로 지정한다.
측정 원본은 `measurements/dadnme_20261101/` 및 `dadnme_smoke_*`에 있다.
PPO/PQN 본학습은 각각 29,999,104 전이, QWOP 최고 설정을 그대로 사용하고,
평가 간격만 1,000 업데이트로 늘린다. PPO가 정상 완료하고 `final.pt`와 정확한
전이 수가 확인된 경우에만 PQN을 시작한다. 알고리즘 간 가중치는 전달하지 않는다.
진행 중인 본학습의 첫 성공 정책으로 원본 Ruffle 영상 및 오디오 믹서 출력 녹화를
수행했다. 본학습 완료와 다른 알고리즘의 결과 비교는 별도로 남아 있다.
