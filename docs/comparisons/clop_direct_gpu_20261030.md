# CLOP 직접 실행과 CUDA 제어 시험 — 2026-10-30

이 문서는 CPU 직접 실행과 제어기만 GPU로 옮긴 초기 시험을 기록한다. 이후 추가한 전체 물리 CUDA 경로는 [전체 GPU 실행 기록](clop_full_gpu_20261030.md)에 따로 설명한다.

CLOP 기본 backend를 `direct`로 전환했다. 원본 시기 Nape를 Node에서 직접 실행하고 CPU worker로 배치 환경을 나눈다. 별도 `direct-cuda-controls` 옵션에서는 다리 위상·모터 제어를 CUDA에서 계산한다. **Nape의 충돌·관절 solver는 두 옵션 모두 CPU에서 실행한다.** 피카츄 배구처럼 전체 물리가 GPU에 상주하는 구현을 완성한 결과로 해석하면 안 된다.

현재 측정에서는 직접 실행의 이득이 컸고, CUDA 제어의 추가 속도 이득은 확인하지 못했다. 따라서 기본 설정은 CPU 직접 실행/6 workers로 두었다. GPU 옵션은 실험용으로 명시적으로 선택할 수 있다. 이번에는 검증용 짧은 학습만 실행했다.

## 구현과 원본 출처

- 공식 SWF: `https://www.foddy.net/legacy/CLOP.swf`, SHA-256 `d99b9109f1c9a18573c9593d6b330db15708faa1367ff3b97a0af80aa30c2bc0`.
- Nape m10.1-r8: [공식 역사 목록](https://lib.haxe.org/legacy/p/nape), [고정 소스](https://haxelib-files.haxe.org/files/nape-m10,1-r8.zip), SHA-256 `de49ed87288c7c0949434c238163d03cb8e2f75f023bacbcee9eab6beaa3bce6`.
- Haxe 2.10: [공식 배포 안내](https://haxe.org/download/version/2.10.0/), Windows archive SHA-256 `89011e6961f40892d66c90bda71b335b022ad0d27ce0ac7705d1a994212e3832`.
- Horse, PhysicsData, Effector는 고정 SWF의 AS3 추출물에서 변환한다. 지형·관절·모터 설정을 새로 추정하지 않는다.
- Nape 소스와 의존성·생성물은 로컬 `games/clop/assets/`에 보존하고 Git 및 wheel에서 제외한다. 원본·생성 파일·구현 소스·Koffi binding 해시는 `assets/direct_provenance.json`에 있다.

`prepare_direct.py`가 의존성 준비, 호환 처리, Nape 컴파일, 게임 코드 변환과 CUDA용 원본 제어 테이블 추출을 재현한다. `flashgame-rl fetch-clop`은 원본 기준 SWF와 direct 자산을 함께 준비한다. Windows, Node.js 18+, FFDec/JRE가 필요하다. Koffi 3.3.3은 기존 로컬 파일을 복사하거나 로컬 npm 설치로 준비하며 Windows CRT를 호출한다.

직접 실행 구현은 `direct_support.cjs`, `direct_scene.cjs`, `direct_worker.cjs`, `direct_runtime.py`이다. 게임 변환은 `transpile_game.py`가 담당한다. worker 수는 고정하며 에피소드마다 새 프로세스를 띄우지 않는다. 원래 시작 위치와 지형, 8 × `1/480` 물리 substep, solver 반복 `17/7`, 원작 표시 시간 `.016`, 물리 후 제어, H/J/K/L 누름·뗌 전이, Lame Mode, 사망·목표 분기와 358개 관측을 유지한다. 음향·스프라이트 처리만 학습 경로에서 제외한다.

## 수치 호환과 실행 최적화

일반 JavaScript Nape 빌드로 처음 실행했을 때에는 첫 프레임부터 관측에 차이가 있었다. Flash 소스의 다음 특성을 복원한 뒤 비교가 일치했다.

1. Flash Nape의 역제곱근은 `sf32 → 0x5f3759df - (bits >> 1) → lf32 → Newton 보정`을 쓴다. JavaScript 빌드의 정확한 `Math.sqrt`로 바꾸면 원본과 달라진다. float32 비트 재해석과 그 뒤 binary64 수식 순서를 보존했다.
2. AVM2의 int/uint 0, Boolean false, 참조 null 및 Number NaN 기본값을 원본 클래스 선언에서 읽어 복원했다.
3. Flash용 유한 infinity 상수 `±1.79e308`과 Windows CRT의 sin/cos/atan2 등을 사용한다. 새로운 독립 CRT 연결부와 기존 QWOP 연결부의 5,000개 함수 비교가 일치했다.
4. Haxe 2.10의 JavaScript 출력에서 조건식 괄호가 빠지는 한 곳은 동일한 조건식을 지역 변수에 대입해 우회한다. 수식 자체를 바꾸지 않는다.
5. Nape namespace를 별도 VM 전역 객체 대신 함수 scope 안에 두고, 이미 설정한 값을 덮어쓰지 않으면서 AS3 필드 layout을 생성자에 미리 만든다. 수치 수정을 통한 속도 향상이 아니다.

이 방식은 당시 소스를 고정해 실행하고 원본 SWF와 확인한 포트다. 최신 Nape로 교체한 구현이 아니다. 버전명만으로 모든 원본 상태에서 동등하다고 주장하지 않으며 아래 유한 검증 범위를 따른다.

## 원본 비교와 기믹 검증

| 검사 | 결과 |
|---|---|
| 이전 Ruffle의 16개 고정 마스크 + 무작위 4열, 각 96업데이트 | 1,920전이의 358개 float32 관측 정확히 일치 |
| 추가 4열: 3/12 교대, 15 고정, seed77 무작위, 0 고정; 각 512업데이트 | 2,048전이의 모든 관측과 보상·종료·프레임·return·거리·점수·성공·속도 통계 정확히 일치 |
| 최종 실행 최적화·제어에서 스프라이트 제거 후 재검사 | 위 두 묶음 재통과, 관측 총 3,968전이 |
| CUDA controller 독립 경로 | 1,024전이 CPU와 관측·통계 일치, inactive 및 same-step reset 포함 |
| 전체 batch를 한 CUDA 호출로 합친 최종 경로 | CPU 및 CUDA learner device에서 배치 일치; 별도 inactive/reset 계약 검사 통과 |
| 목표/추락/Lame Mode fixture | Ruffle 별도 검증 SWF와 terminal 통계 일치, 뒷다리 8개 모터 비활성화 일치 |

기믹 fixture는 위치·입력 카운터를 주입한 검사다. 원래 시작점에서 완주한 플레이 기록이 아니다. 512업데이트 행동열도 자연 사망·목표까지 진행한 검사가 아니라 과제 시간 제한으로 끝났다. Adobe Flash Player 실행이나 모든 상태·장거리 궤적의 동등성 증명은 아니다.

근거:

- `measurements/clop_direct_long_20261030/validation.json`, `parity.npz`: Ruffle 대 직접 실행 2,048전이.
- `measurements/clop_direct_final_20261030/parity.json`, `validate_cached.py`: 최종 구현의 기존 Ruffle 기준 궤적 재검사.
- `measurements/clop_direct_final_20261030/mechanics.json`: 상태 주입 기믹 비교.
- `tests/test_clop.py`: 기본 backend, 이전 체크포인트 provenance, freeze, 마지막 관측, reset, 실제 CUDA batch 비교.

## GPU 실험의 실제 범위

`cuda_controls.py`는 원본 Effector.update, Horse.calculateAngles, Horse.reach의 물리 제어 부분을 CUDA로 옮긴다. GPU는 환경마다 다리 phase/target/stand timer와 20개 모터 rate를 계산한다. 원본 lookup table과 double 연산을 사용하고 `--fmad=false`로 수식 결합을 막는다. CPU는 Nape의 유체·접촉·관절 solver를 실행한다.

피카츄 배구의 NVRTC/Driver 연결부를 재사용한다. 최종 경로에서는 모든 CPU worker의 물리 처리를 기다린 뒤 입력을 합쳐 GPU kernel을 **배치당 한 번** 호출하고 결과를 각 world에 적용한다. CPU↔GPU 전송과 두 단계 worker 통신을 속도 측정에 포함한다. `direct-cuda-controls`는 전체 Nape GPU backend의 별명이 아니다.

초기 CUDA learner 시험에서 worker thread의 CUDA context가 활성화되지 않아 module load가 실패했다. 실제 1원소 allocation/fill로 PyTorch primary context를 활성화하도록 수정했고, 이후 CPU/CUDA learner 모두 통과했다. 최종 batch 합산 경로는 CUDA 제어를 주 스레드에서 한 번 호출한다.

## 환경 처리량

초기화·평가·학습기·저장 비용을 제외하고 **물리 + 제어 + 보상 + 관측 + tensor/worker 통신 전체**를 측정했다. 동작 입력 seed4321, action repeat 1, CPU/Torch 1 thread다. 아래 값은 여러 환경이 처리한 physical frames의 합계다.

동일 작은 구성, 3회 반복 중앙값:

| backend | 환경 수 / CPU workers | frames/s |
|---|---:|---:|
| 원본 Ruffle | 4 / 1 | 20.1 |
| 직접 실행 | 4 / 1 | 239.8 |
| 직접 실행 | 4 / 4 | 399.1 |

같은 4환경/1worker 기준 직접 실행이 약 **12.0배** 빠르다. worker를 늘린 행은 CPU 병렬화 효과까지 포함하므로 같은 조건의 순수 backend 배수와 구분한다. 근거는 `measurements/clop_backends_final_speed_20261030/report.json`이다. 이 묶음의 GPU 항목은 batch 합산 전의 worker별 호출 시제품이므로 최종 GPU 판정에는 사용하지 않는다.

최종 GPU batch 합산 경로, 128환경/6workers, warmup 8배치 뒤 64배치=8,192프레임, 순서를 바꿔 3회 반복:

| backend | 중앙값 frames/s | 반복 범위 |
|---|---:|---:|
| CPU 직접 실행 | 882.4 | 867.8–893.7 |
| CPU Nape + CUDA 다리 제어 | 869.0 | 852.2–873.2 |

GPU 경로는 중앙값 기준 약 **1.5% 느렸고**, 범위도 겹쳤다. 이 실험에서 추가 가속이 확인되지 않아 CPU 직접 실행을 기본값으로 둔다. GPU 경로의 64배치당 시간은 CPU 물리 약 8.9–9.1초, CUDA 제어+전송 약 .074–.104초, CPU 마무리 약 .34–.35초였다. 남은 큰 비용은 CPU Nape 물리다. 모든 물리를 GPU로 옮기면 빨라지거나 느려질 것이라는 결론까지 이 실험으로 확정하지 않는다.

근거는 `measurements/clop_gpu_aggregated_speed_20261030/report.json`이다. GPU는 GTX 1660 SUPER였다. 더 긴 rollout, 다른 CPU 부하, 다른 상태/정책에서는 속도가 달라질 수 있으며 게임 클리어 시간과 학습 처리량을 구분한다.

## PPO 포함 QWOP 비교

같은 4환경/1worker, hidden 64, LayerNorm off, 16-step rollout, 2 minibatches × 2 epochs의 작은 PPO workload를 측정했다. warmup 1update 뒤 2updates=128프레임이며 초기화·평가·저장은 제외했다. 각 게임의 관측과 물리는 다르다.

| 환경 | PPO 포함 frames/s |
|---|---:|
| CLOP direct | 205.1 |
| QWOP Flash direct | 671.4 |
| QWOP HTML5 | 716.6 |

이 짧은 동일 learner 설정에서는 CLOP이 각각 약 3.27배, 3.49배 느리다. 앞서 Ruffle CLOP에서 측정한 37–41배 차이가 직접 실행에서는 줄었다. QWOP의 128환경·큰 모델 장기 학습 기록과 섞어 정확한 전체 학습 ETA를 계산하지 않는다. 근거는 `measurements/clop_qwop_direct_speed_20261030/report.json`이다.

## 학습 연결과 패키징

새 모델·optimizer, seed1, hidden64, 4환경 × 16 rollout steps, 2 updates=128프레임으로 검증했다. PPO는 LayerNorm을 쓰지 않았고 PQN은 기본 LayerNorm을 유지했다. 모델 구조는 앞선 [연결 기록](clop_integration_20261029.md)의 358→64→64와 같으며 PPO는 policy/value 두 head, PQN은 16개 Q 출력을 사용한다. AdamW lr=2.5e-4, γ=.99, 2 minibatches, 2 epochs이다. 검증용 과제/평가 제한은 16업데이트이다.

- `runs/clop/ppo_direct_smoke_20261030`: CPU direct PPO 완료, best/latest/final 저장·독립 재평가.
- `runs/clop/pqn_direct_smoke_20261030`: CPU direct PQN 완료, best/latest/final 저장·독립 재평가.
- `runs/clop/ppo_cuda_aggregated_smoke_20261030`: 최종 합산 CUDA 제어와 CUDA learner PPO 완료, 저장·독립 재평가.
- 관련 통합 검사 20개 통과. 마지막 의존성 준비 변경 후 CLOP 실제 CPU/GPU 검사 7개도 재통과했다.
- wheel을 실제로 열어 Python·bridge·controller 파일 포함과 다운로드 자산 제외를 확인한다. 결과는 `measurements/clop_direct_package_final_20261030/validation.json`에 둔다.

이 짧은 시험은 policy의 완주 성능이나 성공 확률을 측정하는 예산이 아니다. 본 학습을 시작하거나 기존 실험을 이어 학습하지 않았다. 기존 Ruffle 모델과 실행 기록은 보존했고, backend 필드 없는 이전 체크포인트는 계속 Ruffle로 읽는다.
