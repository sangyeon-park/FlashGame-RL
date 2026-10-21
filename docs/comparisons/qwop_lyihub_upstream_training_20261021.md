# LYiHub 제작자 영상의 학습 규모 조사

확인일: 2026-10-21. 영상의 번인 중국어 자막과 화면을 브라우저에서 직접 확인했다. 영상 실행 설정과 공개 예제 설정은 구분한다.

원본: [GitHub](https://github.com/LYiHub/QWOP_rl_training_public), [제작자 YouTube 영상](https://www.youtube.com/watch?v=NgneWNGmq7g), [Bilibili](https://www.bilibili.com/video/BV1bmKp6cERp/).
코드 비교 기준: `a8b29747c03e297f115975f60b8ba11157a1634f`.

## 영상에서 직접 확인한 내용

| 시점 | 내용 | 해석 한계 |
|---|---|---|
| [3:41](https://www.youtube.com/watch?v=NgneWNGmq7g&t=221s) | RND 논문을 제시하며 탐색 보상 설명 | 실제 beta와 적용 기간은 확인되지 않음 |
| [4:07](https://www.youtube.com/watch?v=NgneWNGmq7g&t=247s) | 학습 점수 그래프 가로축이 약 6억까지 표시 | 축의 단위가 step인지 명시되지 않아 정확한 학습 예산으로 확정 불가 |
| [5:50](https://www.youtube.com/watch?v=NgneWNGmq7g&t=350s) | 트랙에서 약 150만 회 시도했다는 설명, 뒤이어 약 45.3초 기록 | 시도의 계수 규칙은 미공개. PPO update나 frame 수가 아님 |
| [10:43](https://www.youtube.com/watch?v=NgneWNGmq7g&t=643s) | 초기 네트워크 128 뉴런씩 2층 | 공개 예제 크기와 일치 |
| [10:55](https://www.youtube.com/watch?v=NgneWNGmq7g&t=655s) | 시험용 노트북에서 5090 데스크톱으로 이전 | CPU, GPU 수, 정확한 학습 처리량 미확인 |
| [10:59–11:01](https://www.youtube.com/watch?v=NgneWNGmq7g&t=659s) | 512 뉴런씩 4층으로 확장 | 허들 학습 문맥. 모든 100m 기록이 이 모델을 썼다는 증거는 아님 |
| [12:21–12:35](https://www.youtube.com/watch?v=NgneWNGmq7g&t=741s) | 누적 게임 경험을 약 18년의 연속 플레이에 비유 | 여러 종목·실험이 포함된 문맥. 단일 모델의 정확한 step 로그가 아님 |
| [12:40–12:44](https://www.youtube.com/watch?v=NgneWNGmq7g&t=760s) | 수천 게임 병렬, 1시간에 수년의 게임 경험을 얻는다고 설명 | 전체 학습을 1시간에 끝냈다는 뜻이 아님 |

영상 설명에는 게시 시점에 100m 기록을 37초까지 개선했다고 적혀 있다. 각 기록의 정확한 설정·학습량 대응표는 확인되지 않았다.

## 공개 코드에서 재현 가능한 예제 설정

[예제 JSON](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/configs/ppo_example.json)과 [학습 코드](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/scripts/train_ppo.py)를 확인했다.

| 항목 | 공개 예제 | 현재 로컬 선형 보상 실험 |
|---|---|---|
| 환경 수 × rollout 길이 | 32 × 128 | 128 × 32 |
| update당 전이 수 | 4,096 | 4,096 |
| 예산 | 100 update = 409,600 전이 | 29,999,104 frame |
| epoch / minibatch | 4 / 4 | 2 / 32 |
| optimizer / 학습률 | Adam / 3e-4 | AdamW / 1e-4 |
| epsilon | 1e-5 | 1e-8 |
| gamma / GAE | 0.99 / 0.95 | 0.99 / 0.95 |
| clip / entropy / value 계수 | 0.2 / 0.01 / 0.5 | 0.2 / 0.01 / 0.5 |
| 은닉층 / 활성화 | 128 × 2 / Tanh | 512 × 2 / ReLU |
| RND | beta=0, 꺼짐 | 사용하지 않음 |
| frame stack | 1 | 1 |
| seed | 1 | 2 |
| 보상 | 원본 진행·완주 보상 | upright × 선형 torso 속도 보상 |

409,600은 최소 실행 예제의 데이터 수다. 영상의 최고 기록 학습량으로 인용하면 안 된다. epoch를 곱한 재사용 횟수도 새 환경 전이 수와 다르다.

로컬 비교 설정: `D:/RL-walk-the-stork/runs/qwop-lyihub/ppo_displacement_linear_v3_seed2_scratch_20261021_112323/config.json`.

## 기록 선별과 평가

[README의 랜덤 최고 기록 추출](https://github.com/LYiHub/QWOP_rl_training_public#抽取随机最佳记录)은 정책의 행동을 확률적으로 샘플링한 4,096 episode 중 가장 빠른 성공 궤적을 저장하는 예제를 제공한다. 이는 추가 학습이 아니다. 영상 기록에 같은 예제 횟수를 사용했는지는 미확인이다. 단일 greedy 평가와 best-of-many 샘플 기록을 동일한 평가로 취급하지 않는다.

## 정확히 알 수 없는 것

- 37초·45.3초 모델 각각의 최종 `global_step`, update 수, seed 수.
- 실제 총 학습 벽시계 시간, 정확한 병렬 환경 수와 stage별 설정.
- RND 가중치·감쇠 일정, 모델 확장·증류·재학습의 구체적인 예산.
- 18년 누적 경험 중 각 종목·실험·평가가 차지하는 비중.

조건부 규모 환산: 18년을 **명목 30Hz 게임시계의 누적 시간**으로 가정하면 `18×365×24×3600×30 = 17,029,440,000` frame이다. 로컬 29,999,104 frame의 약 568배다. 이는 가정에 따른 환산이며 공개된 실제 global_step 값이 아니다. DLL 물리 dt=0.04와 명목 게임시계 30Hz도 구분해야 한다. 이 가정으로 재학습 예산을 자동 결정하지 않는다.

## 증거 보존

직접 확인한 화면 캡처: `D:/RL-walk-the-stork/measurements/qwop_lyihub_video_research_20261021/`.
원격 영상·음원 전체는 다운로드하지 않았다. 기존 실험과 자동화 설정은 변경하지 않았다.
