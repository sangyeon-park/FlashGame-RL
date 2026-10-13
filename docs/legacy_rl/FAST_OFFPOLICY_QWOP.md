> 구조 개편 전 문서입니다. 현행 사용법은 [README](../../README.md)와 [API](../API.md)를 참조하세요. 게임 규칙과 검증의 당시 범위는 본문을 보존했습니다.

# FastTD3 / FlashSAC QWOP 적용 검토 (2026-10-10)

권장 순서: FlashSAC-discrete의 from-scratch 실험을 먼저 진행한다. FastTD3-keys는 연속 행동을 키로 임계 변환하는 연구용 비교군이다. 아래 시간은 검증된 완주까지의 시간이 아닌 고정 물리 프레임 학습 예산의 예상 실행 시간이다. 본 학습은 시작하지 않았다.

## 원본과 현재 적용

- FastTD3: https://arxiv.org/abs/2505.22642 / https://github.com/younggyoseo/FastTD3/tree/229ed59bbf43ea2f7a2d5d90d1076314839944d7
- FlashSAC: https://arxiv.org/abs/2604.04539 / https://github.com/Holiday-Robot/FlashSAC/tree/87edc9061150ae9e962dd84e6544e27a1554b3ab

FastTD3는 TD3에 병렬 수집, 큰 배치, C51 critic, tuning을 결합한다. FlashSAC은 큰 배치와 낮은 UTD에 inverted residual backbone, pre-activation BatchNorm, RMSNorm, cross-batch value prediction, categorical critic, adaptive reward scaling, weight projection, temporally repeated noise를 결합한다.

QWOP는 이산 행동 16개이므로 원본 연속 제어 결과의 재현이라고 부르지 않는다. FlashSAC-discrete는 categorical policy와 각 행동별 C51 분포를 사용하고 16개 행동의 Bellman 기대값을 정확히 합산한다. 탐험에는 반복된 Gumbel noise를 사용한다. Gaussian 목표 표준편차 .15에 대응하는 유일한 categorical entropy는 없으므로 기존 SAC의 .89*ln16을 명시적 변경으로 사용한다. 원본 Gaussian policy/noise와는 다르다.

FastTD3-keys는 원본 actor/critic 클래스를 그대로 사용하고 네 연속 출력을 0보다 크면 Q/W/O/P 누름으로 변환한다. 모든 원래 키 조합이 가능하며 물리·게임 로직은 바뀌지 않는다. 그러나 실제 Q는 행동 임계점에서 불연속이다. actor gradient는 learned critic의 연속 근사에 의존하여 실패할 수 있다. support[-250,250]의 101 atoms는 간격5로 현재 약[-1,1]의 completion return에 거칠다는 문제도 있다. 그래서 우선 권장하지 않는다.

## 해결 설정

| 설정 | FlashSAC-discrete | FastTD3-keys |
|---|---|---|
| 환경 | CPU 128 worlds / 6 physics processes | 동일 |
| 입력 | 기존288차원 | 동일 + online empirical normalization |
| 출력 | categorical16 | tanh4 → key masks16 |
| actor | width128, inverted residual2blocks | 512→256→128→4 |
| critic | twin width256, residual2blocks,16×101head | twin1024→512→256→101, input292 |
| batch | 2048 | 32768 |
| 수집/업데이트 | 1024물리프레임당2 | 128물리프레임당2 |
| UTD | .001953125 | .015625 |
| actor delay | critic2회당1 | 동일 |
| gamma / n-step | .99 / 1 | .99 / 1 |
| tau | .01 | .1 |
| C51 support / atoms | [-5,5] / 101 | [-250,250] / 101 |
| optimizer | fused Adam3e-4→1.5e-4 cosine | AdamW3e-4, weight_decay.1 |
| temperature | auto,initial.01,target.89ln16 | 없음 |
| reward normalize | variance/max return scaling | 없음 |
| replay | CPU1M transitions | CPU1M transitions |
| compute | CUDA FP32 eager | 동일 |

Flash 공개 GPU script는 1024환경에서2updates이므로 UTD2/1024를 채택했다. 본문도 이 값을 사용하지만 appendix 표는2/2048로 서로 다르다. 또한 script의 n-step3과 논문표의1도 다르다. 현재 adapter는 n-step1을 명시적으로 사용한다.

Flash GPU script의 replay10M은 현재288차원에서21.58GiB 이상으로 12GiB Job 제한과 양립하지 않아1M(2.158GiB)으로 제한했다. FastTD3 BaseArgs.buffer_size51200은 각 world 저장 길이여서128환경에서는6,553,600개(15GiB 안팎)다. 이 역시1M 전체 transition으로 줄이고 uniform global replay를 사용한다. 이 차이는 replay 다양성과 희귀 완주 경험 보존에 영향을 줄 수 있다. GTX1660SUPER의 실제 측정은 FP32 eager이며 공식 AMP/compile speedup을 포함하지 않았다.

1024프레임 수집은128환경을8프레임씩 수집한다는 뜻이다. 매 프레임 행동을 재계산하며 action repeat는1을 유지한다. Noise repetition은 noise를 유지하고 현재 관측에서 행동을 다시 계산하는 것으로 action repeat와 다르다.

기존 native Chrome/float64 Box2D, completion_time reward,7500-frame finite horizon, timeout absorbing failure, all-clean minimum landing-time best.pt 기준, tensorboard 경로 규칙을 유지했다. gamma.99와 entropy objective 자체는 undiscounted 완주시간과 같지 않으며, 이번 구현만으로 목표 불일치가 없어지는 것은 아니다.

## 이 컴퓨터에서 측정한 시간

| 방법 | update(ms) | 500만 core(h) | 3000만 core(h) |
|---|---:|---:|---:|
| flashsac_discrete | 84.61 | 0.72 | 4.34 |
| fasttd3_keys | 316.65 | 7.69 | 46.13 |

Core = update_count×median_update_seconds + frames×native(physics+policy-inference)seconds/frame. Synthetic update benchmark은 replay sample, delayed actor/temperature, C51 projection, optimizer, target EMA, finite checks를 포함한다. 실제 게임8192프레임씩의 original-start128환경 rollout과 그 관측으로4gradient updates도 검증했다. 이것은 학습 성능 실험이 아니다. 초기 actor/trajectory의 CPU물리 비용은 학습 후 자세/접촉 빈도와 달라질 수 있고, 전체1M replay가 채워진 뒤 sample 비용도 달라질 수 있다.

권장 계획 예상: Flash 500만 약60–90분 / 3000만 약5–7시간. FastTD3 공개 기본 batch 유지시500만 약8–10시간 / 3000만 약48–60시간. 이는 preflight,평가,checkpoint 등 통상 비용을 더한 대략 범위이며 외부 메모리 보호 대기는 포함하지 않는다. 완주 학습 성공 시간은 알 수 없다.

최근 SAC UTD1은420096프레임/400095updates/98.18분 완료했고 update_region5622.65초였다. 동일 update 비용으로500만은 약20시간,3000만은 약117시간 규모다. PPO3000만의 기존2–3시간과 비교하면 Flash는 SAC보다 빠를 가능성이 높지만 PPO보다 벽시계가 더 빠르다고 보장할 수 없다.

UTD×batch는 대략 새 transition당 gradient에서 재사용되는 sample 횟수다. 기존 SAC UTD1×64=64, Flash(2/1024)×2048=4, FastTD3(2/128)×32768=512다. FastTD3는 gradient 횟수가 적어도 batch 작업량이 매우 커서 이 GPU에서 느린 이유다. Flash의 낮은 UTD는 fresh-world128개로만 생성되는 replay의 다양성이 원본1024환경과 다르므로, 빠른 계산이 충분한 학습 신호를 보장하지 않는다.

## 검증 및 실행

- 37개 SAC/새 알고리즘/reward/timing/resource/Git guard 단위검사 통과.
- Flash C51 projection은 pinned official update.py의 함수와 수치 일치 확인.
- 프로파일 supervisor 정상 exit0, peak Job5.064GiB, GPU peak Flash670MiB / FastTD31074MiB.
- 모든 probe learner는 새 seed/model/optimizer/replay로 생성했다. 다른 학습 checkpoint를 로드하지 않았다.
- Native integration smoke는 별도 작은 예산과 warmup으로 preflight/main 초기 hash 일치, 저장/독립 final 재평가, exit0를 검사한다. 이것을 공개 하이퍼파라미터의 성능 결과로 해석하지 않는다.

구현: RL/fast_offpolicy.py, RL/qwop_fast_offpolicy.py, RL/flash_layers.py. 기존 RL.model.build_model과 RL.evaluate_checkpoint로 저장된 actor를 평가할 수 있다. 준비된 manifest는 frozen source와 SHA256를 보존하며 실행은 기존 RL.qwop_study_launch의 workspace mutex/12GiB256processes WindowsJob/MemoryGate/Git guard를 사용한다.

준비만: python -m RL.qwop_fast_offpolicy --algorithm flashsac_discrete --frames 5000000
실행: python -m RL.qwop_study_launch --manifest <준비된 manifest의 절대 경로>

프로파일 원본: measurements/fast_offpolicy_profile_20261010_173209/profile.json
