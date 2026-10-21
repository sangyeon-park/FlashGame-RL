# Flash QWOP 직접 실행 시제품 검증

이 문서는 초기 시제품 기록이다. 이후 지형·허들·착지와 수치 동일성을 보완해 [완성 검증 및 from-scratch 학습](qwop_flash_direct_training_20261020.md)을 시작했다.

## 결론과 현재 범위

Flash 게임도 원본에서 추출한 상태 전이 코드를 직접 실행하면 에뮬레이터 비용을 줄일 수 있다. 고군분투의 SWF 유래 시뮬레이터와 같은 접근이 QWOP에도 가능하다는 초기 실행 근거를 확보했다. 현재 Ruffle 환경이 느린 것은 Flash 게임이 반드시 실시간으로만 실행되어야 해서가 아니다.

이번 결과물은 **시작 지형에서의 물리·제어·보상·관측 시제품**이다. 정식 학습 환경으로 등록하지 않았다. 기존 `qwop-flash` 학습은 고정된 소스와 Ruffle 실행을 계속 사용한다.

## 구현

- 공식 `athletics.swf` SHA-256: `7ee17224e0e3377f79c5ffc49e8a95f66e700bcba6a427ea79b8b8d108d70e1f`.
- SWF에서 추출한 원래 ActionScript Box2D 74개 클래스를 `transpile_physics.py`로 JavaScript로 변환한다. 다른 버전의 Box2D로 교체하지 않는다.
- 변환기는 이 SWF의 디컴파일 문법에 한정한다. 수식과 계산 순서를 유지하고, 필드 기본값, 클래스 상속, getter/setter, `as` 검사, int/uint 변환을 처리한다. 생성 파일과 74개 입력 파일의 해시는 `assets/plain_physics_manifest.json`에 남긴다.
- 원본 실행에서 신체 16개·관절 11개의 초기 도형, 질량, 마찰, 충돌 필터, 앵커, 모터 설정을 읽는다. 내보내기는 AS3의 숫자 문자열을 JSON으로 전달한다. 물리 상태의 완전한 바이너리 복제라는 주장은 하지 않는다.
- Body 표시 좌표 갱신 → Joint 스프링 갱신 → Box2D `Step(.04,5)` → Athletics 제어 순서를 유지한다. 키 입력의 물리적 효과는 다음 프레임에 나타난다. 플래그 이벤트의 `WakeUp()` 호출도 반영했다.
- 음향·렌더링·Flash 이벤트 방송 대신 직접 호출하며, 기존과 같은 288개 관측 및 humanoid+speed 보상을 계산한다.

## 유한 궤적 비교

검증 파일: `measurements/qwop_flash_fast_20261020_v2/parity.json`, 각 행동열의 `*.npz`, `source_hashes.json`.

원본 SWF의 Box2D를 실행하는 기존 Ruffle 동기식 환경을 기준으로 비교했다. Adobe Flash Player와 직접 비교한 결과는 아니다.

| 비교 | 결과 |
|---|---|
| 행동열 | O 고정, QO/WP 교대, seed123 무작위, 16가지 고정 키 마스크, seed0–15 무작위: 총 35개 |
| 비교한 전이 | 4,488프레임, 행동열당 최대 300프레임 또는 원본 종료까지 |
| 궤적 길이 | 전부 일치 |
| 접촉·카메라·키·게임 상태 채널 244–287 | float32 전부 일치 |
| 매 프레임 보상 | float32 전부 일치 |
| 신체 관측 채널 0–111 최대 절대 차이 | `5.960464477539063e-08` (정규화된 관측 단위) |
| 전체 288개 관측의 최대 절대 차이 | `9.5367431640625e-07` |

초기 세 행동열에서는 차이가 약 `1.74e-15` 이하였지만, 더 긴 seed6 행동열에서는 float32 한 단위 수준의 차이도 관찰했다. 따라서 **비트 단위 완전 동일**이라는 판정을 내리지 않는다. 작은 수치 차이가 장기 접촉 궤적에 어떤 영향을 주는지도 아직 검증하지 않았다.

## 속도 측정

검증 파일: `measurements/qwop_flash_fast_20261020_v2/benchmark.json`.

단일 프로세스, 22환경, O 고정 입력과 에피소드 reset, 200배치 warm-up 후 300배치(6,600 물리 프레임). 양쪽 모두 물리·보상·관측을 계산했다. Ruffle 측정에는 Python과의 소켓 통신이 포함되며, 직접 실행은 Node 프로세스 안에서 계산했다. 다른 학습과 검증 작업도 실행 중이었다.

| 실행 방식 | 처리량 | 측정 시간 |
|---|---:|---:|
| 원본 SWF / Ruffle + bridge | 287.0 physical frames/s | 23.00초 |
| 추출 코드 직접 실행 | 4,536.9 physical frames/s | 1.45초 |

이 제한된 측정에서는 약 **15.8배** 빨랐다. PPO 업데이트, 253차원 관측 투영, 6-worker 병렬 실행, 장거리 지형 비용을 포함한 전체 학습 배수나 완료 시간은 측정하지 않았다. 기존 학습 ETA에 이 배수를 그대로 적용하면 안 된다.

## 정식 학습 전 남은 항목

1. 지형 재생성 및 원본의 신체·shape 생성/제거 순서 보존. 시제품은 표시 x가 1,366px 이상 또는 -1,366px 미만이 되면 명시적으로 중단한다.
2. 50m 허들 생성·충돌, 100m 모래밭 및 착지 판정의 전체 진행 검증.
3. Flash 표시 행렬과 joint 표시 좌표 변환의 장기 동일성 검증. 현재는 초기 구간에 필요한 계산을 구현했다.
4. 장기 궤적·다중 환경·reset·inactive mask와 실제 PPO 경로를 포함한 검증 및 처리량 측정.

## 재현

로컬 FFDec/Ruffle과 기존 원본 추출물이 필요하다. 생성 자산은 Git에서 제외한다.

```powershell
python -m games.qwop_flash.build
python -m games.qwop_flash.extract_geometry
python -m games.qwop_flash.transpile_physics
python -m games.qwop_flash.validate_fast --output measurements/NEW_DIRECT_VALIDATION
python -m games.qwop_flash.benchmark_fast --output measurements/NEW_DIRECT_BENCHMARK
```

소스: `games/qwop_flash/fast_scene.cjs`, `transpile_physics.py`, `geometry_probe.as`, `extract_geometry.py`, `validate_fast.py`, `benchmark_fast.py`.
