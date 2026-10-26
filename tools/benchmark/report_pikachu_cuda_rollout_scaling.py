"""Build throughput, latency and equal-batch tables from a completed sweep."""
import argparse
import json
import math
from pathlib import Path
import statistics


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    data=json.loads(args.input.read_text(encoding='utf-8'))
    if not data.get('completed_at'):raise ValueError('Benchmark still running')
    groups={}
    hashes={}
    for r in data['runs']:
        groups.setdefault((r['num_envs'],r['num_steps']),[]).append(r)
        hashes.setdefault(r['seed'],set()).add(r['initial_model_sha256'])
    assert all(len(h)==1 for h in hashes.values())
    rows=[]
    for (n,t),runs in sorted(groups.items()):
        assert len(runs)==data['protocol']['repeats']
        times={k:statistics.median(statistics.mean(x[k] for x in r['records']) for r in runs)
               for k in ('rollout_s','gae_s','optimizer_s','total_s')}
        repeat_fps=[n*t/statistics.mean(x['total_s'] for x in r['records']) for r in runs]
        rows.append(dict(num_envs=n,num_steps=t,batch_size=n*t,minibatch_size=n*t//32,
                         nominal_seconds=t/25,ppo_fps=n*t/times['total_s'],
                         min_repeat_fps=min(repeat_fps),max_repeat_fps=max(repeat_fps),
                         update_seconds=times['total_s'],phase_seconds=times,
                         peak_allocated_mib=max(r['peak_allocated_bytes'] for r in runs)/2**20,
                         cycles_per_30m=30000000//(n*t),repeats=len(runs)))
    result=dict(hardware=data['hardware'],protocol=data['protocol'],rows=rows,raw_results=str(args.input),
                all_initial_weights_match_by_seed=True,
                all_buffers_on_cuda=all(r['buffers_on_cuda'] for r in data['runs']),
                gae=dict(gamma=.99,gae_lambda=.95,coefficient=.99*.95,
                         e_folding_steps=-1/math.log(.99*.95),
                         residual_coefficients={str(t):(.99*.95)**t for t in (32,64,128,256)}),
                scope='Throughput and memory; no policy-quality optimum established')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# 피카츄 CUDA num_steps 확장 측정 (2026-10-23)','',
        '이전 num_envs sweep에 이어 num_steps=32/64/128, 일부 256을 측정했다. '
        '총 rollout 크기가 같은 배치 구성도 비교해 시간 방향 수집과 환경 병렬화의 효과를 분리했다.','',
        '## 조건','',
        '- GTX 1660 SUPER 6GB, PyTorch 2.7.1+cu126, CUDA current_selfplay. '
        'num_envs는 학습자 stream 수, 물리 세계 수는 절반이다.',
        '- 공유 ReLU 256×256, LayerNorm 없음, AdamW lr=0.00025, gamma=.99, GAE lambda=.95. '
        '32 minibatch×2 epoch=64 optimizer.step/수집 사이클, SIGReg 없음.',
        '- 세 seed 2601/2602/2603, 조합 순서를 반복마다 무작위화. 초기 모델 hash는 같은 seed의 모든 조합에서 일치.',
        '- 2 update warmup 후 3 update 실제 정책 수집·GAE·optimizer 및 기존 learner 통계 측정. '
        'CUDA 경계 synchronize. 표는 반복별 평균 시간의 중앙값으로 계산한 처리량이다.',
        '- 초기화·평가·TensorBoard·checkpoint·plasticity 제외. 기존 장기 실행을 재개하거나 설정을 변경하지 않았다.',
        '- PyTorch allocator 3GiB 예산. 메모리는 PyTorch 최대 할당량이며 화면/브라우저·CUDA context 등을 포함한 전체 GPU 사용량이 아니다.',
        '- num_minibatches=32를 고정했으므로 B=N×T 증가 시 minibatch 크기도 B/32로 커진다. '
        'num_steps만의 순수 연산 효과와 minibatch 확대 효과가 모두 포함된다.','',
        '## 전체 결과','',
        '| num_envs | num_steps | 총 rollout 전이 | minibatch 크기 | PPO frame/s | 사이클 초 | PyTorch 최대 MiB | 3000만 전이의 사이클 수 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['num_envs']:,} | {r['num_steps']} | {r['batch_size']:,} | {r['minibatch_size']:,} | "
                     f"{r['ppo_fps']:,.0f} | {r['update_seconds']:.3f} | {r['peak_allocated_mib']:.1f} | {r['cycles_per_30m']:,} |")
    lines += ['', '## 같은 데이터 크기에서 비교','',
        '각 그룹은 rollout 크기·minibatch 크기·optimizer step 수가 같다. '
        '환경 궤적·종료 위치와 RNG 소비는 다르므로 동일 경험의 비교는 아니다.','',
        '| rollout 전이 수 | num_envs×num_steps | PPO frame/s | 수집 ms | GAE ms | optimizer ms |',
        '|---:|---|---:|---:|---:|---:|']
    batch_groups={}
    for r in rows:batch_groups.setdefault(r['batch_size'],[]).append(r)
    for batch,items in sorted(batch_groups.items()):
        if len(items)<2:continue
        for r in items:
            phase=r['phase_seconds']
            lines.append(f"| {batch:,} | {r['num_envs']}×{r['num_steps']} | {r['ppo_fps']:,.0f} | "
                         f"{phase['rollout_s']*1000:.1f} | {phase['gae_s']*1000:.1f} | {phase['optimizer_s']*1000:.1f} |")
    lookup={(r['num_envs'],r['num_steps']):r for r in rows}
    base=lookup[(8192,32)];balanced=lookup[(8192,128)];long=lookup[(8192,256)]
    faster=lookup[(16384,128)];parallel=lookup[(65536,32)]
    lines += ['', '## 이번 측정에서의 시작점','',
        f"- **8192×128**: {balanced['ppo_fps']:,.0f} frame/s, PyTorch 최대 {balanced['peak_allocated_mib']:.1f}MiB. "
        f"8192×32 대비 처리량 {balanced['ppo_fps']/base['ppo_fps']:.2f}배. "
        '긴 연속 구간과 처리량의 절충을 위한 공학적 시작값이며, 최종 승률의 최적값은 아니다.',
        '- 더 작은 rollout을 유지하려면 **8192×64**도 후보. B=524288이며 128 step 조합보다 수집→최적화 사이클이 자주 온다.',
        f"- 처리량을 우선하면서 128 step을 원하면 **16384×128**: {faster['ppo_fps']:,.0f} frame/s. "
        f"같은 B의 65536×32 처리량의 {faster['ppo_fps']/parallel['ppo_fps']*100:.1f}%를 유지했다. "
        '이전 32-step sweep의 큰 num_envs 권장값은 긴 rollout을 허용할 때 유일한 선택이 아니다.',
        f"- 8192에서 128→256은 B와 수집 길이가 두 배지만 처리량은 {(long['ppo_fps']/balanced['ppo_fps']-1)*100:.1f}% 증가했다. "
        '장기 학습 증거 없이 256을 기본 시작값으로 채택할 근거는 약하다.',
        '', '## 해석 범위','',
        '- num_steps를 늘리면 각 stream에서 최적화 전에 관측하는 연속 구간이 길어진다. '
        '일반 모드 25Hz 기준 32/64/128/256 step은 1.28/2.56/5.12/10.24초다. wall-clock 대기는 없다.',
        '- 긴 rollout은 GAE의 수집 경계가 덜 자주 생기게 하지만, timestep 수 자체가 효과적인 신용 할당 길이를 결정하지는 않는다. '
        '[GAE 논문 식 16](https://arxiv.org/pdf/1506.02438)의 TD residual 가중치는 (gamma×lambda)^k다.',
        f"- 이번 gamma=.99, lambda=.95의 계수는 .9405, e-fold 길이는 {result['gae']['e_folding_steps']:.2f} step이다. "
        f"32/64/128 step 뒤 계수는 {(.99*.95)**32:.4f}/{(.99*.95)**64:.4f}/{(.99*.95)**128:.6f}. "
        '따라서 T를 무조건 크게 잡는 것이 장기 보상 학습의 해법이라는 근거는 없다. gamma/lambda는 이번에 바꾸지 않았다.',
        '- gamma=lambda=1의 MC 경로나 512-wide/독립 좌우 모델은 이번 속도 수치로 대체하지 않는다.',
        '- 시간 순서의 GAE는 각 stream 안에서 계산하고, 이후만 flatten한다. '
        '수집 경계는 episode 종료가 아니며 남은 tail은 critic 값으로 bootstrap한다.',
        '- 큰 B는 같은 전이 예산에서 수집→최적화 사이클 수를 줄이고 평가 주기(eval_interval의 단위는 사이클)도 늘린다. '
        '최종 승률·표본 효율의 최적값은 별도 학습 비교가 필요하다.',
        '- 원자료의 terminal_coverage는 이 짧은 학습 중 방문한 궤적의 보조 통계로만 보존한다. '
        '조합별 좋은 정책이나 일반 승률의 증거로 사용하지 않는다.','',
        '## 재현','', '```powershell',
        'python -m tools.benchmark.pikachu_cuda_rollout_scaling --output measurements/pikachu_rollout_scaling_new',
        '```','',f'원자료: `{args.input.as_posix()}`. 각 update 시간·loss·buffer 장치·초기 모델 hash·resolved 설정·시작 시 source hash를 보존했다.',
        '같은 디렉터리의 JSON에는 개별 반복의 처리량 범위와 표의 수치를 저장했다.']
    args.output.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(rows=rows,all_buffers_on_cuda=result['all_buffers_on_cuda']),indent=2))


if __name__=='__main__':main()
