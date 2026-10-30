# CLOP 전체 물리 CUDA 실행 — 2026-10-30

`cuda-nape` backend를 추가했다. 원본 시기 Nape의 충돌·유체·모든 관절 solver·적분·접촉 캐시·콜백과 Horse 제어, 보상, 관측을 GPU에서 실행한다. 초기 세계는 CPU에서 한 번 만들고 직렬화한다. 이후 물리 스텝에서 Node나 CPU solver를 호출하지 않는다. reset은 GPU에 보관한 초기 상태를 복사하고, 임시 객체도 GPU에서 회수한다.

전체 실행은 구현했지만 현재 속도는 CPU보다 낮다. 기본값은 `direct`로 유지하고 `cuda-nape`는 명시적으로 선택하는 실험 옵션으로 제공한다. 장시간 학습은 시작하지 않았으며 PPO/PQN 연결 검사만 새 seed로 실행했다.

## 원본 코드와 실행 구조

기준은 [CPU 직접 실행 기록](clop_direct_gpu_20261030.md)의 고정 Nape m10.1-r8/Haxe 2.10 및 SWF 추출 Horse·PhysicsData·Effector다. 해당 CPU 경로는 원본 Ruffle SWF와 유한 궤적으로 비교한 경로다.

1. `gpu_compile.cjs`: Haxe가 생성한 JavaScript의 함수·분기·반복문·동적 호출·참조를 명령으로 변환한다. Acorn 8.14.0을 고정하며 배포 archive SHA-256은 `04c1f5545e4e9140e288bb56b4cbbc4ffd730213e6331330e2bcefc649462104`다.
2. `gpu_export.cjs`: 원래 시작 세계의 객체·prototype·정적 pool·closure·배열을 추출한다. 초기 상태를 시간 진행 없이 생성한다. 생성물은 약 80,751개 객체와 450,852개 속성이며 `assets/gpu_program/`에 저장한다.
3. `gpu_vm.cu`: 환경별 독립 heap과 호출 stack에서 원본 명령을 실행한다. 객체 속성 hash table, Flash 필드 기본값, 함수 호출과 closure, 배열 연산, warm-start/cache 및 pool 변경이 모두 GPU에 남는다. 원래의 순차 solver 순서를 환경별 스레드가 유지한다.
4. `gpu_driver.cjs`: 원래의 게임 종료·점수·다리 제어와 358개 관측/9개 통계를 GPU 실행기에 연결한다. 물리 8 substeps 뒤 제어라는 순서, dt `1/480`, solver 반복 `17/7`, 표시 시간 `.016`을 유지한다.
5. `gpu_runtime.py`: PyTorch 소유 메모리와 NVRTC/CUDA Driver를 사용한다. Windows 화면 GPU에서 한 kernel이 오래 실행되지 않도록 기본 100,000명령 단위로 나눠 실행하고 완료 상태만 읽는다. CPU 물리로 돌아가는 fallback은 없다.
6. `envs/clop/gpu_env.py`: 공통 tensor/Gym/PPO/PQN 계약에 연결한다. inactive 행, 시간 제한, 자연 종료, reset 전 마지막 관측, 통계와 반환값 복사를 처리한다.

실행기에는 총 5,411개 함수가 들어 있다. CPU 초기화에 쓰이는 `$extend`와 진단 문자열 생성 helper 한 개는 GPU 명령 구현에서 제외했다. 지원하지 않는 함수나 native 연산을 실행하면 명시적으로 실패한다. 예외 후 catch로 복구하는 동작도 지원 범위 밖이다. CLOP의 검증된 정상 물리 경로에는 이 helper들이 필요하지 않았다. 모든 Nape 기능/입력/오류 처리에 대한 범용 JavaScript 실행기라고 주장하지 않는다.

물리는 FP64이며 FMA를 끈다. Flash 역제곱근의 float32 bit hack을 보존한다. GPU의 삼각함수는 CUDA 함수를 사용하므로 Windows CRT와 모든 값에서 비트 단위로 같다고 보장하지 않는다. 관측 비교와 기믹 비교의 유한 검증 범위를 따른다.

임시 객체를 회수하지 않은 초기 시험은 14프레임 뒤 heap 한도에 도달했다. 최종 경로에는 GPU mark/sweep와 free list를 추가했다. prototype·정적 pool·closure·현재 세계에서 도달 가능한 객체를 보존하고 hash tombstone을 관리한다. 수치 비교를 통과하면서 반복 스텝의 객체 수가 안정되는 것을 확인했다. 환경당 약 25 MiB의 작업 공간과 공통 코드/초기 template 공간이 필요하며, 시작 전에 GPU 여유 메모리를 확인한다.

## 검증

- CPU에서 실행한 GPU 게임 driver와 기존 direct 게임 driver: 128프레임 × 367개 값 일치. 게임 콜백을 연결할 때 listener 배열의 순서를 가정하지 않고 실제 BEGIN/END/ONGOING 종류로 선택한다.
- 원래 시작 상태, 0 고정·15 고정·3/12 교대·seed24681 무작위: 4환경 × 16프레임의 23,488개 float32 값이 CPU와 정확히 일치했다. GPU 객체 회수 포함 결과는 `measurements/clop_full_gpu_gc_20261030/report.json`과 `transitions.npz`에 있다.
- 최종 구현은 같은 프로토콜을 32프레임까지 확장해 128전이를 통과했다. 총 46,976개 값 중 46,972개가 정확히 같았으며 최대 절대 차이는 `4.66e-10`이었다. 최신 결과와 원시 전이는 `measurements/clop_full_gpu_final_20261030/parity/`에 있다. 코드가 요구하는 허용 오차는 `atol=rtol=1e-6`이며 종료·성공·프레임 등의 이산 값은 정확히 비교했다.
- 목표·추락·Lame Mode를 주입한 별도 3환경 fixture는 통계 9개 및 모터 활성 상태가 CPU와 일치했다. 전체 1,101개 값의 최대 차이는 약 `1.23e-16`이었다. `measurements/clop_full_gpu_final_20261030/mechanics.json`. 이 검사는 원래 시작점에서 완주한 플레이가 아니다.
- 실제 CUDA backend의 inactive 행, 두 프레임 시간 제한, 같은 step의 autoreset, reset 전 관측 보존 및 반복 reset을 CPU와 비교했다. CPU `DirectRunner.step`을 호출하면 실패하도록 막은 상태에서도 GPU step이 통과했다.
- CLOP와 공유 CUDA launcher를 사용하는 피카츄 배구 검사 총 16개 통과. 피카츄 배구의 기존 128-thread 기본값을 유지하고, CLOP에서만 실행 단위를 선택한다.
- PPO/PQN은 각각 새 seed9183, 2환경 × 2스텝, 1회 업데이트, hidden32, lr0.00025, minibatch2, epoch1로 완료했다. 모델 값 변경, `final.pt` 저장·재로딩, 유한 가중치 및 CUDA backend provenance를 확인했다. PPO LayerNorm은 끄고 PQN은 유지했다. `runs/clop/full_cuda_smoke_20261030/summary.json`. 평가는 두 프레임뿐이며 정책 성능/성공률의 근거로 사용하지 않는다.

## 속도

GTX 1660 SUPER, 환경 32개, seed317의 같은 행동열, warmup 1 batch 후 2 batch(총 64전이), 반복 1회. 초기화와 learner 계산은 제외한 전체 환경 처리량이다. 짧은 예비 측정이므로 장시간 정상 상태의 정밀 추정치는 아니다.

| 경로 | 처리량 |
|---|---:|
| CPU `direct`, worker 6개 | 385.10 fps |
| 전체 CUDA, block당 128 threads | 0.747 fps |
| 전체 CUDA, block당 1 thread | 4.671 fps |

실행 단위를 바꿔 약 6.25배 개선했지만, 같은 시험에서 CPU가 최종 GPU 경로보다 약 82.4배 빨랐다. 환경별 실행 분기를 서로 묶지 않도록 block 크기 1을 CLOP 기본으로 선택했다. 근거는 `measurements/clop_full_gpu_speed_20261030/report.json`이다. 이 변경은 피카츄 배구의 block 크기를 바꾸지 않는다.

최종 코드의 같은 짧은 프로토콜 재측정은 CPU **461.84 fps**, CUDA **4.848 fps**로 약 **95.3배** 차이였다. `measurements/clop_full_gpu_final_20261030/speed/report.json`. 반복 1회의 짧은 측정에서 CPU와 GPU 수치 모두 변동했으며, 두 측정 모두 현재 GPU 경로의 학습 속도 이득을 확인하지 못했다.

현재 실행기는 프레임마다 환경별 약 천만 개의 명령과 동적 객체 접근을 처리한다. 전체 물리를 GPU에서 실행한다는 사실만으로 GPU에 적합한 계산 배치가 되지는 않는다. 처리량을 높이려면 hot solver의 직접 CUDA 코드 생성, 객체 접근의 정적 구조화 및 데이터 배치를 추가로 최적화해야 한다. 현재 경로는 그 작업을 비교할 원본 실행 기준으로 보존한다.

## 재현

CPU 직접 실행 자산을 먼저 준비한 Windows/Node/CUDA PyTorch 환경에서:

```powershell
python -m games.clop.prepare_gpu
python -m games.clop.validate_gpu --output measurements/NEW_FULL_GPU_PARITY --count 4 --steps 32
python -m games.clop.validate_gpu_mechanics --output measurements/NEW_FULL_GPU_MECHANICS.json
$env:CLOP_TEST_CUDA='1'
$env:CLOP_TEST_FULL_CUDA='1'
python -m unittest tests.test_clop tests.test_pikachu_cuda -v
python -m games.clop.benchmark_cuda --output measurements/NEW_FULL_GPU_SPEED --count 32 --steps 2 --blocks 128 1
```

공통 학습 CLI에서는 `--env-config configs/games/clop_cuda_nape_env.json --device cuda`를 지정한다. 전체 물리 GPU 경로는 CPU보다 느리므로 큰 학습을 기본으로 시작하지 않는다. 짧은 연결 검사는 `python -m games.clop.smoke_gpu_training --output runs/clop/NEW_CUDA_SMOKE`로 재현할 수 있다. 실제 모델과 모든 최종 설정은 학습 전에 출력하고 `startup_summary.txt`에 남긴다.

다운로드한 원본·parser·명령·snapshot은 Git/wheel에 포함하지 않는다. `prepare_gpu`가 생성 파일과 구현 소스 해시를 기록하며, 실행 시 생성물 변경과 compiler 입력 변경을 검사한다. 소유한 `.cu` 실행기와 변환/연결 코드는 wheel에 포함한다.
