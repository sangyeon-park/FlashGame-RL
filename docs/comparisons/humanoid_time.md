# humanoid와 humanoid+time 보상 실험

기존 QWOP run 보상의 공개 이름은 `humanoid`다. `--task humanoid`는 기존 `run`과 같은 보상을 선택하며 과거 run checkpoint와 기본값은 보존한다. 신규 task는 `humanoid+time`이다.

```text
humanoid:      r = height * upright * control * move
humanoid+time: r = height * upright * control * move - epsilon
epsilon 기본값 = 0.06 / physical frame (게임 시간 1초당 1.8점)
```

비용은 실제 진행한 각 물리 frame에만 부과한다. 종료 frame도 포함하고 reset에는 부과하지 않는다. repeat2에서는 실제2frame이면 총.12, 첫 frame에서 끝나면.06이다. H/V/토크와 관측253/행동16/물리/종료/horizon은 동일하다. 범위는[0,1]에서[-.06,.94]로 바뀌며 clip하지 않는다. 별도 보너스나 실패 페널티는 추가하지 않는다.

수정 위치: envs/qwop/reward.js의 qwopFrameReward 분기. 값은 CLI `--humanoid-time-cost` 또는 EnvConfig.qwop_humanoid_time_cost로 설정한다. Chrome/Node/embedded/다중 프로세스에서 공통 함수를 사용한다. 비용은 유한한0이상 값이며0은 baseline 동등성 확인용이다.

## 이 실험이 확인하는 것

작은 시간 비용이 학습·완주 시간에 미치는 영향을 확인하는 비교다. 최소 완주 시간 목표를 보장하는 보상은 아니다. 고정된 trajectory에서 새 return은 기존return-epsilon×frames다.

| 이전 PQN 모델 | humanoid return | 이전 .01 재계산 | 새 .06 재계산 |
|---|---:|---:|---:|
|리턴 최고,7500frame timeout|1567.2257|1492.2257|1117.2257|
|빠른 정상완주,1618frame|1256.4745|1240.2945|1159.3945|

과거 모델의 저장 지표로 계산했으며 이번에 재생하지 않았다. 기존 .01에서는 순위가 그대로였고 .06에서는 이 두 고정 trajectory의 순위가 뒤집힌다. 역전 기준은 약.05283/frame이다. 새로 학습하는 모든 정책의 순위까지 보장하는 값은 아니다. 자세·속도 보상과 유한 종료의 구조적 문제도 남는다. gamma=.99에서 충분히 긴 episode의 discounted constant 비용은 약-.06/(1-.99)=-6로 포화하므로 초기 가치에 대한 완주 시간 구분도 약할 수 있다.

평가 기록에는 net ep_return, 원래 humanoid_ep_return, time_cost_total을 함께 저장한다. TensorBoard에도 eval/humanoid_ep_return, eval/time_cost_total을 기록해 서로 다른 보상 scale을 구분한다. best.pt는새netreturn 최대, best_fast.pt는정상착지 최소시간이며기준을바꾸지않는다.

## 0.06 비교 실험

직전 PPO LayerNorm을 기준으로 task와 비용만 변경한다. fresh seed1, hidden512×512,LayerNorm,lr=.0001,gamma=.99,128env×32rollout,32minibatches,2epochs,CPU,Chrome6process,약3000만step. 이전 checkpoint를 resume하지 않는다.

```powershell
conda activate walk-the-stork
Set-Location D:\RL-walk-the-stork
python -u -m training.train `
  --game qwop --task 'humanoid+time' --algorithm ppo `
  --humanoid-time-cost 0.06 `
  --total-timesteps 30000000 --seed 1 --device cpu `
  --hidden-size 512 --learning-rate 0.0001 --gamma 0.99 --layer-norm `
  --num-envs 128 --num-steps 32 --num-minibatches 32 --update-epochs 2 `
  --qwop-backend chrome --qwop-workers 6 --qwop-worker-mode process `
  --eval-interval 100 --baseline-episodes 100 --progress-interval 10 `
  --output runs/qwop/ppo_humanoid_time006_h512_layernorm_seed1
```

학습 전 출력되는 resolved config에 humanoid+time과 .06/physical frame을 확인한다. 비교 지표는 정상착지완주시간/최종모델/성공평가횟수/원래humanoidreturn/netreturn/진단이다. 새학습의 결과가 나오기 전 성능향상을 단정하지 않는다.


이전 0.01 실험과 checkpoint의 저장 설정은 그대로 보존한다. 과거 checkpoint를 평가하거나 resume하면 저장된 0.01을 사용하며 새 기본값으로 바꾸지 않는다. 0.06 비교 실험은 새로 초기화하고 별도 결과 폴더를 사용한다.
