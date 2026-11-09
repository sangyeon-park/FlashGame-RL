"""Replay a Fancy Pants training-environment episode in Ruffle web and compare every frame.

The episode comes from the headless environment (random or checkpoint policy). Its frame-level key
log and clock seed drive both the harness 'native' SWF in the engine and the harness 'ruffle' SWF in
Ruffle web 0.6.0 (page clock pinned so random() matches); the per-frame state traces must agree.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from games.fancypants.compare_traces import compare, field_names
from games.fancypants.ruffle_trace import collect, rng_seed
from games.fancypants.runtime import ROOT, node_executable


def episode_masks(seed, steps, checkpoint=None, action_seed=0, sample_seed=None, stall_steps=450):
    # sample_seed: draw the policy's actions with this torch seed instead of argmax.
    # stall_steps: 0 plays on without the stall cut, as eval_fancypants does.
    from envs.fancypants.config import FancyConfig
    from envs.fancypants.env import FancyBatch
    policy, reward_mode = None, 'route'
    if checkpoint:
        from models.mlp import build_model
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
        policy = build_model(ckpt['config']).eval()
        policy.load_state_dict(ckpt['model_state_dict'])
        # The policy sees the observation of the reward mode it was trained with.
        reward_mode = ckpt.get('env_config', {}).get('reward_mode', 'route')
    env = FancyBatch(FancyConfig(workers=1, max_episode_steps=steps, stall_steps=stall_steps, reward_mode=reward_mode), 1, 'cpu', seed=seed, autoreset=False)
    rng = np.random.default_rng(action_seed)
    generator = None if sample_seed is None else torch.Generator().manual_seed(sample_seed)
    info = dict(steps=0, success=False)
    try:
        obs = env.reset(options=dict(seeds=[seed]))
        for _ in range(steps):
            with torch.inference_mode():
                if policy is None:
                    action = torch.as_tensor(rng.integers(18, size=1))
                elif generator is not None:
                    action = torch.multinomial(torch.softmax(policy(obs), -1), 1, generator=generator)[:, 0]
                else:
                    action = policy(obs).argmax(-1)
            result = env.step(action)
            info.update(steps=int(result.episode_frames[0]), success=bool(result.episode_success[0]),
                        progress=float(result.episode_distance[0]), rank=float(result.episode_rank[0]))
            if bool(result.terminated[0] | result.truncated[0]):
                break
            obs = result.obs
        clock, masks = env.masks(0)
    finally:
        env.close()
    return clock, masks, info


def verify(output, *, seed=10001, steps=2000, checkpoint=None, action_seed=0, sample_seed=None, frame_rate=300):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    clock, masks, info = episode_masks(seed, steps, checkpoint, action_seed, sample_seed)
    (output/'masks.json').write_text(json.dumps(masks), encoding='utf-8')
    node = node_executable()
    original = ROOT/'assets/FancyPants.swf'
    subprocess.run([node, str(ROOT/'harness.cjs'), str(original), str(output/'native.swf'), 'native'], check=True)
    subprocess.run([node, str(ROOT/'harness.cjs'), str(original), str(output/'ruffle.swf'), 'ruffle', str(output/'masks.json')], check=True)
    frames = len(masks) + 2
    engine = subprocess.run([node, str(ROOT/'run_engine.cjs'), str(output/'native.swf'), str(frames), str(rng_seed(clock)),
                             str(output/'masks.json')], check=True, capture_output=True, text=True).stdout
    (output/'engine_trace.txt').write_text(engine, encoding='utf-8', newline='\n')
    lines, _ = collect(output/'ruffle.swf', len(masks) - 1, clock_ms=clock, frame_rate=frame_rate,
                       log=output/'ruffle_console.txt')
    (output/'ruffle_trace.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
    result = compare(output/'ruffle_trace.txt', output/'engine_trace.txt', names=field_names())
    report = dict(seed=seed, clock_ms=clock, rng_seed=rng_seed(clock), input_frames=len(masks), episode=info,
                  checkpoint=str(checkpoint) if checkpoint else None, action_seed=action_seed,
                  ruffle_lines=len(lines), **result)
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--seed', type=int, default=10001)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--action-seed', type=int, default=0)
    p.add_argument('--sample-seed', type=int, help='sample the checkpoint policy with this torch seed (default: argmax)')
    a = p.parse_args()
    print(json.dumps(verify(a.output, seed=a.seed, steps=a.steps, checkpoint=a.checkpoint, action_seed=a.action_seed,
                                sample_seed=a.sample_seed), indent=2))


if __name__ == '__main__':
    main()
