# QWOP 세 환경 처리 속도 실측

2026-10-20 로컬 CPU에서 측정했다. 게임 내 달리기 기록이 아니라 학습 시스템의 **물리 프레임 처리량**이다. 사용자 요청에 따라 환경과 PPO 업데이트를 분리했다.

## 조건

- 128환경, 행동 반복1, CPU, PyTorch1thread, 각 환경의 현재 학습 설정 사용.
- HTML5: 기존 Chrome backend/process worker6개. Flash: 기존 direct Node backend/worker6개. LYiHub: 원본 DLL을 호출하는 현재 scalar API 기반128환경 어댑터. worker 수를 동일하게 만든 실험이 아니라 실제 사용하는 세 구성을 비교한다.
- 환경 측정: 같은 seed7321의16행동 균등 난수 tape. warmup64배치 후256배치=32,768물리프레임 측정. 반환 관측/보상/자동reset/tensor변환 비용 포함. 서로 다른 물리 때문에 실제 궤적과 reset 횟수는 달라진다.
- PPO 측정: 새 seed2 모델·optimizer, 128×32=4,096프레임/update, 32minibatch×2epoch=64optimizer step/update. warmup2update 후8update 측정. 모든 벤치마크 가중치는 폐기한다.
- 3회 반복, 실행 순서 HTML5/Flash/LYiHub → Flash/LYiHub/HTML5 → LYiHub/HTML5/Flash. 표는 회별 처리량의 중앙값.
- 원본68차원/Tanh와 기존253차원/ReLU 차이를 유지했다. 동일한 물리·관측·모델 비용만을 분리한 실험은 아니다.
- 학습 중인 LYiHub PPO를 중단하지 않고 동시 측정했다. 벤치마크는 WMI로 도구 job 밖에서 실행했다. CPU는6physical/12logical cores다. 초기화·평가·로그·저장·plasticity 진단 비용은 측정 시간에서 제외했다.

## 결과

| 환경 | 환경만 frame/s | 반복 범위 | PPO 포함 frame/s | 반복 범위 |
|---|---:|---:|---:|---:|
| HTML5 | 13,787 | 13,337–14,535 | 3,269 | 3,233–3,309 |
| Flash direct | 15,235 | 14,350–15,705 | 4,854 | 4,733–4,882 |
| QWOP-LYiHub | 28,055 | 27,228–28,173 | 5,575 | 5,563–5,857 |

LYiHub 환경 처리량은 HTML5 대비 **2.03배**, Flash 대비 **1.84배**다. PPO 포함 처리량은 각각 **1.71배**, **1.15배**다.

4,096프레임당 PPO 시간의 평균 분해:

| 환경 | 환경 step | 행동 추론 | 결과 기록/value | returns | optimizer 학습 | 합계 |
|---|---:|---:|---:|---:|---:|---:|
| HTML5 | 295ms | 98ms | 45ms | 8ms | 807ms | 1,253ms |
| Flash | 234ms | 60ms | 45ms | 5ms | 505ms | 849ms |
| LYiHub | 146ms | 58ms | 42ms | 5ms | 471ms | 723ms |

LYiHub는 같은 프로세스 안에서 DLL을 호출한다. HTML5/Flash는 브라우저/Node worker 통신과 더 큰 관측의 전달·변환이 필요하다. 이것이 속도 차이를 설명하는 구현상의 요인이다. 단, 이번 측정은 DLL 내부 계산·IPC·변환 각각을 독립적으로 제거한 인과 실험은 아니다.

LYiHub에서도 optimizer 업데이트가 전체 시간의 약65%라 환경만큼 학습 전체가 빨라지지는 않는다. HTML5와 Flash는 같은 모델 구성인데도 optimizer 시간이 다르다. backend의 상시 process 부하·동시 학습·CPU 스케줄링 등이 포함된 수치이므로 이 차이를 네트워크 구조만의 효과로 해석하지 않는다.

## 장기 실행과의 구분

기존 완료 실험의 실제29,999,104프레임 시간은 HTML5 **111.4분**, Flash V2.5 **116.5분**이었다. 두 기록은 과거의 다른 부하 조건에서 평가/저장 등을 포함한 실행 시간이다. 새 짧은 벤치마크의 결과와 섞어 배속을 계산하지 않는다. LYiHub는 아직 완료되지 않았으므로 같은 예산의 실제 총시간은 확정할 수 없다.

현재 짧은 PPO 처리량만29,999,104프레임으로 선형 환산하면 HTML5153.0분, Flash103.0분, LYiHub89.7분이다. 평가/저장 등은 제외되므로 완료시간 예측으로 보장하지 않는다. 벤치마크 중 실제 LYiHub 학습은638,976프레임 더 진행했다. 동시 실행으로 CPU 경쟁이 있었으며, 학습을 pause/resume하거나 설정을 바꾸지는 않았다.

## 증거와 재실행

결과 폴더: `measurements/qwop_three_env_speed_20261020_185142/`.

- `report.json`: 모든 설정, 9회 실행, update별 세부 시간, 시작/종료 시 활성 학습 status.
- `context.json`: 배속, 과거 실행 기록과 측정 코드 hash.
- `benchmark_source.py`: 실행 코드 사본. `stderr.log`는 비어 있고 `passed=true`다. 실행 종료와 자체 worker 정리를 확인했다.

원본 실행 코드는 [qwop_three_env_speed.py](../../tools/benchmark/qwop_three_env_speed.py)다. Windows에서 도구의 상속 job 외부에서 실행해야 이번 측정과 같은 수명/스케줄링 조건을 확보할 수 있다. 벤치마크 실행 자체는 기존 학습 파일이나 가중치를 수정하지 않는다.

## 장기 실행 완료 후 추가 확인 (20:18 KST)

LYiHub도 동일29,999,104프레임 예산을 완료했다. 실제 경과시간은88.33분, 평균5,660.53frame/s다. 과거 완료 기록인 HTML5111.41분, Flash V2.5 116.48분과 비교하면 경과시간은 각각20.7%,24.2% 짧다(처리량1.26배,1.32배). 다만 서로 다른 시점·CPU 부하·물리·관측/활성화·평가 궤적의 장기 실행이므로 위에서 수행한 동시조건 짧은 벤치마크의1.71배/1.15배와 구별한다. LYiHub 최고 greedy82.8m/최종81.1m로 완주하지 못했으므로 학습 처리 속도 향상을 정책 성능 향상으로 해석하지 않는다.
