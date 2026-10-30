# CLOP Nape 네이티브 실행 — 2026-10-30

## 현재 결론

역사적 Nape m10.1-r8 소스를 Haxe 2.10 C++ 출력과 hxcpp로 빌드한 **`backend=native`**를 추가했다. 같은 Python 파이프 규약에서 기존 `direct`(Node) 실행과 모든 관측·종료 전 관측·통계 배열이 **비트 단위로 일치**했다. 128환경·6 worker 환경 처리량은 `direct` 대비 약 3.5배다(아래 표). 같은 날 사용자 결정으로 기본 backend를 `native`로 바꿨다(`ClopConfig`, `configs/games/clop_env.json`). Node 실행은 `configs/games/clop_direct_env.json`으로 선택하며, 저장된 체크포인트는 기록된 backend를 유지한다. 본 학습은 재시작하지 않았다.

처음 시도에서 첫 행동 프레임부터 상태가 달랐던 원인은 두 가지였다. 둘 다 수정했고 원본 Nape 물리 수식은 바꾸지 않았다.

1. **Haxe 2.10 C++ 타입 추론으로 역제곱근이 정수가 됨.** `ZPP_Math.invsqrt`의 본문 `untyped __global__.clopInvSqrt(x)`는 타입이 없어 Int로 단일화됐다. 생성 코드가 `int ZPP_Math_obj::invsqrt(Float)`이 되어 Flash bit-hack 역제곱근(예: 1.00814)이 1로 잘렸고, 이를 쓰는 `sqrt`도 정수 블록이 됐다. JavaScript에는 정수 타입이 없어 direct 경로에는 드러나지 않았다. `Float` 지역 변수와 `sqrt`/`invsqrt`의 명시적 `:Float` 반환형으로 고쳤다.
2. **게임 제어 번역의 연산자 우선순위.** Haxe는 `%`를 `*`보다 먼저 결합한다. 수동 번역한 `p*16%1`은 `p*(16%1)=0`이 되어 다리 목표각 보간이 사라졌다. AS3 원본처럼 `(p*16)%1`로 고쳤다. Nape 자체는 두 target 모두 같은 Haxe 의미라 영향이 없고, 번역한 게임 로직만 해당한다.

## 진단 과정

1. 기존 진단 출력(초기 상태 + raw substep 8개)을 Node와 비교했다. 초기 상태·질량·관성은 같고 첫 substep의 속도가 약 1e-2 달랐다.
2. AVM2 Number 기본값(NaN 대 0)은 결과를 바꾸지 않았다. export를 Node에서 재구성한 장면은 원본과 9행 모두 일치해 export가 아닌 C++ Nape 쪽 차이로 좁혔다.
3. 장면 부분집합을 실행 인자로 고르는 진단 실행 파일로 이분 탐색했다. 제약 없이 두 `foot` body만 있어도 달랐고, 원인은 충돌이 아니라 발에 붙은 **유체 원(fluid circle)**과 다른 발 polygon의 FluidArbiter였다.
4. 같은 계측 Haxe 소스를 JS와 C++로 각각 컴파일해 trace를 대조했다. 원-다각형 절단 꼭짓점은 모두 같고, 원호 면적 계산의 변 법선만 달랐다. native에서는 `ZPP_Math.invsqrt`가 정확히 1을 반환했고 생성 C++ 선언에서 `int` 반환형을 확인했다.
5. 수정 후 전체 장면(32 body, 73 제약, listener 유무)에서 raw substep 480개가 비트 단위로 일치했다. 이후 게임 규약 대조에서 key press 직후 모터 rate 차이를 찾아 `%` 우선순위를 고쳤다.

## 구조

| 파일 | 역할 |
|---|---|
| `games/clop/prepare_native.py` | 고정 hxcpp·GCC 준비, Nape·hxcpp GC 패치, 장면 export, Haxe C++ 생성, 증분 컴파일, `build_provenance.json` 기록 |
| `games/clop/native/ClopNative.hx.txt` | `ClopWorld`(장면, Horse 제어, 충돌 callback, 관측/통계, dispose)와 `direct_worker.cjs`와 같은 파이프 명령 0/1/2. 진단용 3(전역 CbType 목록 크기), 4(compact 전후 GC 사용량) |
| `games/clop/native/generate_native.py` | `scene.json`에서 body/shape/제약 생성 코드와 제어 표 삽입 |
| `games/clop/native/sweep_broadphase.hx.txt` | `sweep_fast.cjs` mode 2를 C++ Nape에 옮긴 broadphase. 원래 후보 순서를 유지한다 |
| `games/clop/native/io.cpp`, `compat.*` | 길이 접두 binary 파이프, Flash invsqrt, Windows CRT 수학 |
| `games/clop/native_runtime.py` | `NativeRunner`. `DirectRunner`와 같은 요청/응답 해석, 실행 파일·direct 자산 hash 검사 |
| `games/clop/validate_native.py` | 같은 행동열·active mask로 direct와 native의 모든 반환 배열을 비트 단위로 비교 |
| `tools/benchmark/clop_native.py` | 고정 행동열 환경 처리량 측정 |
| `configs/games/clop_env.json` / `clop_direct_env.json` | 기본 `backend=native` / 비교용 `direct`, 각 6 workers |

각 world는 CLOP 원래 시작 상태를 export한 장면에서 새로 만든다. Nape의 상대적 id 순서가 arbiter·body 집합 순서에 쓰이므로 export id 배치를 world slot마다 `2^30 + slot×stride`로 옮겨 재사용한다. Node의 새 world처럼 자연 번호 객체보다 항상 크다. world를 버릴 때 `Space.clear()` 뒤 그 world가 등록한 전역 CbType 항목만 제거한다([힙 누수 수정](clop_heap_fix_20261030.md)과 같은 방식).

`direct_scene.cjs`와 같은 순서로 시간·전방 키 카운터·Lame Mode·목표/추락 판정 → `space.step(1/480,17,7)` 8회 → 입력 전이·effector·목표각·모터 rate를 계산한다. 관측 358개와 통계 9개는 같은 double 식을 float32로 바꾼다. Effector 속도 7.75는 상수 접기를 피하려고 실행 시 배열 값으로 곱한다.

## 검증

| 검사 | 결과 |
|---|---|
| raw Nape substep, 전체 장면 480개 | 비트 단위 일치 |
| `validate_native` 16환경 × 6,000 step, 제한 900, inactive 5%, seed 7 | 96,000전이 비트 일치, 완료 에피소드 186(게임 종료 148, 시간 제한 38), SHA-256 `0b17881e…` |
| `validate_native` 8환경 × 6,000 step, 제한 18,000, seed 31 | 48,000전이 비트 일치, 게임 종료 81회, SHA-256 `53311b59…` |
| `tests.test_clop` | 12건 중 10건 통과, 2건은 CUDA 전용으로 건너뜀(native 비트 대조·batch 수명 검사 포함) |
| PPO 학습 CLI, `backend=native` 설정, 16환경 × 32 step, 2,048 step | 완료, 평가(18,000프레임 1회)·checkpoint 저장, 종료 후 native 프로세스 0개. 학습 결과 주장은 아니다 |

direct는 이전 기록에서 원본 SWF/Ruffle 궤적과 대조한 경로다. native는 그 direct와 비교했다. 유한 행동열 증거이며 모든 상태의 동등성 증명은 아니다.

## 속도

128환경, 고정 무작위 행동열(seed 971), warmup 8배치 후 128배치(16,384전이) 측정, 3회 반복 중앙값. 환경 step만 측정했다(물리·제어·보상·관측·전송·autoreset 포함, 정책 추론·PPO 업데이트 제외). 6 physical / 12 logical core CPU.

| 구성 | 전이/초(중앙값) | 반복 3회 | direct 6 대비 |
|---|---:|---|---:|
| direct, 6 workers | 1,140 | 1,140 / 1,067 / 1,185 | 1.0× |
| native, 6 workers | 4,000 | 4,225 / 3,751 / 4,000 | 3.5× |
| native, 12 workers | 4,984 | 4,875 / 4,984 / 5,478 | 4.4× |

같은 무작위 행동열의 단일 프로세스 비교(`validate_native`의 시간 합계)에서도 native가 약 2.9배 빨랐다(16환경 252s 대 86s, 8환경 134s 대 46s). 이 측정은 환경 step만 포함하므로 PPO 업데이트를 포함한 전체 학습 속도 향상은 이보다 작다. 이전 [rollout 최적화 기록](clop_rollout_opt_20261030.md)의 direct 1,418전이/초와 같은 날 다른 시점의 측정이며 직접 비교하지 않는다.

측정 중 찾은 세 가지 비용을 고쳤다. 모두 반환 배열과 Nape 리스트·node pool의 최종 상태를 바꾸지 않으며, 수정 전후 `validate_native`의 전체 배열 SHA-256이 같았다.

- **broadphase 임시 배열.** `sweep_fast.cjs`를 옮긴 첫 버전은 매 broadphase마다 hxcpp `splice`로 약 500개 원소 배열을 새로 만들었다. 16 world 실행에서 step 시간이 17 → 52ms로 계속 늘었다. 길이를 유지한 배열을 index로 재사용하도록 바꾼 뒤 3,000 step 동안 약 16ms로 일정했다.
- **world 폐기의 전역 등록 해제.** `ZNPList.remove()`는 항목마다 전역 목록을 처음부터 찾는다. 16 world에서는 ANY_SHAPE 목록이 약 8,240개라 world 하나를 버리는 데 약 91ms였다. 한 world의 등록은 생성 시 목록 앞에 연속 블록으로 들어가고 이후 다른 world는 앞에만 추가하므로, 블록 앞 node를 한 번 찾은 뒤 같은 순서로 `erase`한다. 블록이 나뉜 경우에는 원래 `remove()`로 처리한다. reset 비용은 world당 45ms(8 world, Node 약 80ms) → 약 6ms, 16 world에서 약 120ms → 8ms가 됐다. 같은 per-element 해제가 Node direct reset이 느린 원인이기도 하지만 direct 코드는 바꾸지 않았다.

전역 CbType 목록 크기(body/shape/제약 등록, listener, CbSet)는 16 world·reset 수백 회 동안 일정했다.

- **hxcpp GC 수집 시점.** 2012년 hxcpp Immix GC는 조각난 빈 줄도 여유 공간으로 계산해 heap을 늘리지 않는다. 오래 실행한 worker에서는 지형 polygon 479개를 만드는 world 생성 중 block을 채울 때마다 약 150MiB 전체 mark가 반복됐다(gdb 표본 대부분이 `MarkAll`/`Collect`). 16 world reset이 476ms → 4.2s로 늘었다. 마지막 수집 이후 할당이 live heap의 절반에 이르거나 전체 block이 live의 3배를 넘을 때만 수집하도록 `GCInternal.cpp`를 패치하고 `HXCPP_GC_MOVING` 조각 모음을 켰다. GC 시점은 Nape 값에 영향을 주지 않는다(weak reference·finalizer 없음).

수집 정책별 16 world, 제한 150 step, 무작위 행동(약 170 reset/1,500 step) 결과:

| 정책 | step 시간(초기 → 24,000 step) | RSS |
|---|---|---|
| hxcpp 원래 정책 | 17 → 42ms, 계속 증가 | 약 184–197MiB에서 정체 |
| 할당 예산만 | 약 15ms로 일정 | 223 → 858MiB, 계속 증가 |
| 할당 예산 + 3배 상한 + 조각 모음(채택) | 16.7 → 약 21ms | 약 260–290MiB에서 정체 |

전체 compact 뒤 live heap은 150–175MiB 범위로 증가하지 않았다. Nape 전역 pool이 최대 사용량까지 커진 상태다.

## 재현

```powershell
python -m games.clop.prepare_direct
python -m games.clop.prepare_native
python -m games.clop.validate_native --output measurements/NEW_CLOP_NATIVE_PARITY.json --envs 16 --steps 6000 --limit 900
python -m tools.benchmark.clop_native --output measurements/NEW_CLOP_NATIVE_SPEED
python -m flashgame_rl train --game clop --algorithm ppo --env-config configs/games/clop_env.json --num-envs 128 --num-steps 32 --num-minibatches 4 --total-timesteps 128000
```

Node.js가 PATH에 없으면 `FLASHGAME_NODE`로 지정한다(장면 export와 direct 대조에 필요). 생성 소스·객체·실행 파일은 Git에서 제외되는 `games/clop/assets/native/`에 있다. 측정 근거는 `measurements/clop_native_parity_20261030/`, `measurements/clop_native_speed_20261030/`에 있다.

## 한계

- Windows x64와 `ucrtbase.dll` 수학 함수만 검증했다.
- 이전 진단용 `NativeProbe`(`generate_probe.py`, `ProbeBody.hx.txt`, `reference_probe.cjs`)는 이 worker로 대체됐으며 학습에 쓰지 않는다. 앞선 `measurements/clop_native_20261030/`의 97행 궤적은 수정 전 실패 기록이다.
- `direct-cuda-controls`의 CUDA 제어 분리 명령(10/11)은 native worker에 없다.
