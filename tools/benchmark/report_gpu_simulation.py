"""Summarize synchronized GPU simulation measurements without rerunning them."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    groups={}
    for row in data['runs']:
        key=(row['num_envs'],row['device'],row['backend'])
        groups.setdefault(key,[]).append(row)
    rows=[]
    for (n,device,backend),runs in sorted(groups.items()):
        times={key:statistics.median(statistics.mean(r[key] for r in run['records']) for run in runs)
               for key in ('rollout_s','gae_s','optimizer_s','total_s')}
        rows.append(dict(num_envs=n,device=device,backend=backend,repeats=len(runs),
                         environment_fps=statistics.median(r['environment_fps'] for r in runs),
                         ppo_fps=n*32/times['total_s'],median_repeat_mean_seconds=times,
                         all_buffers_on_device=all(r['buffers_on_device'] for r in runs)))
    # Device comparisons use the same CPU-initialized weights for each seed/count.
    hashes={}
    for r in data['runs']:
        key=(r['num_envs'],r['seed'])
        hashes.setdefault(key,set()).add(r['initial_model_sha256'])
    assert all(len(values)==1 for values in hashes.values())
    return data,rows


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--stork',type=Path,required=True)
    parser.add_argument('--pikachu',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    stork,srows=summarize(args.stork);pikachu,prows=summarize(args.pikachu)
    report=dict(hardware=pikachu['hardware'],stork=srows,pikachu=prows,
                stork_cpu_cuda_parity=stork['cpu_cuda_parity'],
                raw_measurements=dict(stork=str(args.stork),pikachu=str(args.pikachu)),
                validation=dict(regression_tests=69,regression_failures=0,final_cuda_tests=8,
                                final_cuda_failures=0,exact_js_transitions=6043),
                scope='Disposable performance benchmark; not a policy quality/convergence comparison')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    lines=['# GPU 시뮬레이션 측정 및 피카츄 CUDA backend (2026-10-23)','',
        '외다리 걷기의 기존 Torch CPU/CUDA 구현을 먼저 측정하고, 피카츄에 선택형 CUDA backend를 추가했다. '
        '기존 Node backend는 기본값으로 유지한다. 장기 학습·기존 run 재개는 수행하지 않았다.','',
        f"측정 GPU: {pikachu['hardware']['gpu']}; PyTorch {pikachu['hardware']['torch']}, CUDA {pikachu['hardware']['cuda']}. "
        'CPU intra-op/inter-op 1 thread. 같은 기기에서 각 조합을 순차 실행했다.','',
        '## 조건','',
        '- 128×32 및 1024×32, 공유 ReLU MLP 256×256, LayerNorm 없음. AdamW lr=0.00025, '
        'gamma=.99, GAE lambda=.95, 32 minibatch×2 epoch=64 optimizer step/update. SIGReg 없음.',
        '- seed 1701/1702/1703, 반복마다 장치 실행 순서를 뒤집음. 동일 seed/환경 수의 초기 모델 hash 일치 확인.',
        '- 환경만: 고정 행동 0, 32배치 warmup 뒤 128배치 측정. 관측·보상·종료·자동 reset 포함.',
        '- PPO 포함: 실제 정책 행동 수집·GAE·optimizer·기존 learner 통계 비용. 2 update warmup 뒤 4 update 측정.',
        '- CUDA 시간 경계마다 synchronize. 표는 3회 반복 처리량의 중앙값(환경), 반복별 평균 시간의 중앙값에서 계산한 처리량(PPO).',
        '- 준비·컴파일·평가·TensorBoard·체크포인트·plasticity 제외. 학습 전체 wall-clock이나 정책 성능의 배속이 아니다.',
        '- 피카츄는 current_selfplay. 128/1024는 학습자 stream 수이며 물리 세계 수는 64/512. '
        '원본 평가/DuckLL 학습의 속도 측정은 아니다. CPU/CUDA RNG 스케줄 차이로 동일 경험은 아니다.',
        '- 외다리 걷기 float64 물리를 유지. 피카츄 CUDA는 원본 정수 물리를 이식. float32 물리 전환으로 얻은 배속이 아니다.','']
    for title,rows in [('외다리 걷기',srows),('피카츄 배구',prows)]:
        lines += [f'## {title}','','| stream/환경 수 | 시뮬레이션 | 정책·업데이트 | 환경만 frame/s | PPO 포함 frame/s |',
                  '|---:|---|---|---:|---:|']
        for r in rows:
            backend=('Torch '+r['device'].upper()) if r['backend']=='default' else r['backend'].upper()
            lines.append(f"| {r['num_envs']} | {backend} | {r['device'].upper()} | {r['environment_fps']:,.0f} | {r['ppo_fps']:,.0f} |")
        lines.append('')
    def get(rows,n,device,backend):return next(r for r in rows if (r['num_envs'],r['device'],r['backend'])==(n,device,backend))
    cpu=get(prows,1024,'cpu','node');gpu=get(prows,1024,'cuda','cuda');hybrid=get(prows,1024,'cuda','node')
    lines += ['## 해석','',
        f"1024 stream의 피카츄 CUDA는 Node+CPU 대비 환경 처리량 {gpu['environment_fps']/cpu['environment_fps']:.2f}배, "
        f"PPO 포함 {gpu['ppo_fps']/cpu['ppo_fps']:.2f}배다. Node+GPU 학습 대비 PPO 포함 {gpu['ppo_fps']/hybrid['ppo_fps']:.2f}배다. "
        '시뮬레이션 배속이 optimizer 비용을 없애지는 않는다.',
        '128 stream에서는 작은 GPU 연산/optimizer 호출 비용 때문에 전체 CPU가 더 빠를 수 있다. '
        'GPU 사용 자체를 속도 향상으로 판단하지 않는다. 환경 수 확대는 PPO batch와 minibatch 크기도 바꾸므로 정책 학습 효과는 별도 검증해야 한다.','',
        '## 검증','',
        '- 원본 JS 6,043개 전이: 두 선수의 모든 미래 전이에 필요한 내부 상태, 공 상태, RNG, '
        '관측 및 종료 이벤트 일치. 랜덤/내장 AI, 양쪽 서브, jitter/random ball start, 벽·네트·충돌·회복 경계 포함.',
        '- 종료 전 관측 보존, timeout 양쪽 -1, 좌우 canonical action, 자동 reset, 로컬 RNG 재현성, '
        '과거 정책 rally 유지/동결, PyTorch 별도 stream, 실제 PPO GPU 업데이트 및 trainer 저장/원본 JS 평가 확인.',
        '- 관련 회귀 69개 통과. 최종 CUDA 8개 재검증 통과. wheel 내 CUDA source/runtime/config 포함 확인.',
        f"- 외다리 걷기 고정 행동 32,768 전이: 종료·보상·프레임 일치, float64 상태 최대 절대차 "
        f"{stork['cpu_cuda_parity']['max_state_abs_error']:.3g}; 관측 최대 절대차 {stork['cpu_cuda_parity']['max_obs_abs_error']:.3g}. "
        'CPU/GPU 부동소수점 연산의 비트 동일성은 주장하지 않는다.',
        '- 유한 검사이며 모든 상태의 동치나 GPU로 학습한 정책의 원본 성능을 보장하지 않는다.','',
        '## 사용 및 원자료','',
        '[설치·사용·지원 범위](../GPU_SIMULATION.md). DuckLL 학습은 Node를 사용하며 CUDA로 자동 대체하지 않는다. '
        '정기/최종 평가는 CUDA 학습도 원본 JS/DuckLL에서 수행한다.','',
        f"- 외다리 원자료: `{args.stork.as_posix()}`",
        f"- 피카츄 원자료: `{args.pikachu.as_posix()}`",
        '- 검증 로그: `measurements/gpu_simulation_validation_20261023/`, `measurements/gpu_simulation_cuda_final_validation_20261023/`.',
        '- 원자료 JSON에 각 update 시간, 초기 모델 hash, resolved 설정, 시작 시 source hash, buffer 장치를 저장했다.',
        '- 같은 디렉터리의 JSON 요약은 위 표의 기계 판독용 값이다.']
    args.output.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
