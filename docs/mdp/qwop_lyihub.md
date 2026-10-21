# QWOP-LYiHub

`qwop-lyihub`는 기존 HTML5 `qwop`, 원본 Flash `qwop-flash`와 별도로 등록한 세 번째 환경이다. [LYiHub 공개 저장소](https://github.com/LYiHub/QWOP_rl_training_public/tree/a8b29747c03e297f115975f60b8ba11157a1634f)의 배포 DLL과 공개 C++/Python task를 그대로 실행한다. Flash와 물리가 같다는 의미는 아니다.

## 원본 보존 범위

- 고정 commit: `a8b29747c03e297f115975f60b8ba11157a1634f`.
- `running_physics.dll` SHA256: `7e4efccb76fd157321bb9e41bbf643ad501e37c205aed0198fb60b89159964be`.
- 원본 파일 30개의 hash는 [provenance](../../games/qwop_lyihub/provenance.json)에 있다. DLL과 공개 task 소스는 수정하지 않았다.
- [runtime](../../games/qwop_lyihub/runtime.py)이 원본 `RunningGameEnv`를 불러온다. [배치 어댑터](../../envs/qwop_lyihub/env.py)는 각 원본 인스턴스의 반환값을 tensor로 옮기고 terminal observation과 자동 reset을 관리한다.
- 배포 DLL 내부는 공개되어 있지 않다. 내부 물리를 재작성하거나 역공학한 환경이 아니다. DLL 라이선스와 원본 고지를 vendor에 보존한다.

## 관측·행동·보상·종료

`classic_100m`의 관측은 원본 float32 **68차원**이다. 몸체 12개마다 카메라 상대 x, y, 라디안 각도, x/y 속도 5개를 넣고, 점수·시각·다음 허들/모래 구간 거리·실패/점프/양발 접지 플래그 8개를 추가한다. 기본 `policy_encoding=raw_v0`는 추가 정규화·스케일 변환·프레임 누적을 하지 않는다. 선택 가능한 `physical_units_v1`은 원본 관측에 고정 아핀 변환을 적용한 정책 입력이며 [정규화 정의와 ReLU 실험](../comparisons/qwop_lyihub_normalized_relu_20261020.md)에 수식과 검증을 기록했다. 물리/task와 행동은 변경하지 않는다. 행동은 `Q=1,W=2,O=4,P=8` 비트마스크의 16조합이며 한 번의 step은 원본 API 한 번의 step이다.

classic의 보상은 지금까지 최고 전진 점수의 증가분이다. `c_t=clip(score_t,0,100)`, `p_t=max(p_(t-1),c_t)`라면 `r_t=max(0,c_t-p_(t-1))`이고, 실패 또는 시간초과 시 10을 뺀다. 그 외 착지 성공 시 `120-sim_time`을 더한다. 보상 상태의 reset 처리도 원본 코드에 맡긴다. [원본 구현](../../games/qwop_lyihub/vendor/src/reward_profiles.cpp)을 실행하며 이 수식을 별도로 복제하지 않는다.

classic은 실패 또는 원본 `jump_landed`에서 terminated, `sim_time>=120`에서 truncated가 된다. 성공은 terminated이면서 실패·시간초과가 아닌 경우다. 100m 통과만으로 성공 처리하지 않는다. 기록 시간은 DLL `sim_time`을 쓰며 명목 게임 시계는 30Hz다. 물리 적분 dt `0.04`와 게임 시계의 1/30초를 구분한다.

같은 어댑터가 원본 `hurdle_110m`(66차원, 120초), `long_jump_30m`(68차원, 45초)도 지원한다. 각 모드의 보상은 해당 원본 profile만 허용한다. 현재 장기 실험은 classic만 사용한다.

## 동일성 검증

[검증기](../../games/qwop_lyihub/validate.py)는 원본 scalar API와 새 배치 환경에 동일 행동열을 주고 관측·보상을 float32 비트 단위로 비교한다. 세 모드의 고정/교대/난수 행동, 실제 native timeout, 원본 C++ vector API와의 8환경 비교, 종료 관측·자동 reset·비활성 행 격리를 포함한다. 2026-10-20 검증에서 **27,043 전이 프레임**이 일치했다. 원본 파일 hash도 모두 유지됐다.

이는 같은 배포 DLL과 공개 task를 사용하면서 어댑터가 검증한 전이를 보존했다는 증거다. 모든 가능한 궤적·다른 컴파일러/운영체제에 대한 수학적 증명은 아니며, 기존 Flash/HTML5 환경과 같다는 증거도 아니다.

## 재현

CPython 3.10 Windows x64를 사용한다. vendor는 git에 추가하지 않으며 다음 도구로 고정 배포본을 복구하고 공개 확장 모듈을 빌드한다. DLL은 그대로 사용한다. 빌드 환경/명령은 [build manifest](../../games/qwop_lyihub/build_manifest.json)에 기록한다.

```powershell
python -m games.qwop_lyihub.fetch
python -m games.qwop_lyihub.build --zig <zig.exe의 절대 경로>
python -m games.qwop_lyihub.validate --output measurements/qwop_lyihub_parity.json
python -m unittest tests.test_qwop_lyihub
```

실험 설정과 활성 실행 경로는 [실험 기록](../comparisons/qwop_lyihub_experiment_20261020.md)을 참조한다. 환경 동일성과 학습 알고리즘의 재현은 별개다.

사용자가2026-10-21명시적으로승인한별도task `upright_speed_displacement`는높이/토크항을1로고정하고전진위치차분속도×수직성보상과7500frame한도를사용한다. 물리는같지만원본native task와보상·시간제한이다르다. [수식·검증·새학습경로](../comparisons/qwop_lyihub_displacement_experiment_20261021.md)를참조한다.
