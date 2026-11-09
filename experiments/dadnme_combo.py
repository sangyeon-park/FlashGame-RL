"""Prepare a fresh PPO-only combo-variety run from the previous PPO settings."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

from envs.dadnme.config import DadConfig
from experiments.dadnme_sequence import ROOT, write
from games.dadnme.combo_reward import COMBO_FAMILIES


def prepare(*, smoke=False, mode='combo_v3', horse=False, init_from=None, total=None, length_weight=0.0, clear_bonus=0.0, boss_scale=1.0, boss_hurt=0.0, prefix_bonus=0.0, prefix_ladder=False, juggle_start=False, stage=None):
    source = ROOT/'measurements/dadnme_native_20261101_132522/manifest.json'
    reference = json.loads(source.read_text())
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    label = (('smoke_' if smoke else '')+mode+(f'_len{length_weight:g}' if length_weight else '')+(f'_clear{clear_bonus:g}' if clear_bonus else '')+(f'_boss{boss_scale:g}' if boss_scale != 1 else '')+(f'_hurt{boss_hurt:g}' if boss_hurt else '')+(f'_prefix{prefix_bonus:g}' if prefix_bonus else '')+('_ladder' if prefix_ladder else '')+('_jstart' if juggle_start else '')+(f"_stage{round(stage['step']/1e6)}M" if stage else '')
             +('_horse' if horse else '')+('_warm' if init_from else '')+'_'+stamp)
    group = ROOT/'measurements'/('dadnme_'+label)
    env = DadConfig(backend='native', workers=1 if smoke else 6, reward_mode=mode, horse_enemy=horse, combo_length_weight=length_weight, combo_clear_bonus=clear_bonus, combo_boss_scale=boss_scale, combo_boss_hurt=boss_hurt, combo_prefix_bonus=prefix_bonus, combo_prefix_ladder=prefix_ladder, combo_juggle_start=juggle_start, combo_stage=stage,
                    eval_episodes=2, eval_max_steps=128 if smoke else 20000)
    job = next(j for j in reference['jobs'] if j['algorithm'] == 'ppo')
    learner = dict(job['config'])
    if smoke:
        learner.update(num_envs=4, num_steps=32, num_minibatches=4,
                       eval_interval=1, plasticity_interval=1000)
    manifest = dict(group=str(group), source=str(ROOT),
        total_timesteps=256 if smoke else (total or reference['total_timesteps']),
        env_config=env.to_dict(),
        jobs=[dict(algorithm='ppo', config=learner, output=str(ROOT/'runs/dadnme'/('ppo_'+label)),
                   **({'init_from': str(Path(init_from).resolve())} if init_from else {}))],
        swf_sha256=hashlib.sha256((ROOT/'games/dadnme/assets/DadNMe.swf').read_bytes()).hexdigest(),
        combo_registry=list(COMBO_FAMILIES), combo_registry_version='accepted_chain_damage_v1',
        observation_dim=env.observation_dim, hyperparameter_source=str(source),
        note='PPO only; previous learner settings and fixed evaluation seeds 10001/10002. Same training SWF. '
             + ('Policy weights warm-started from init_from (fresh optimizer, step count and best history). ' if init_from
                else 'Fresh policy; no previous checkpoint is resumed. ')
             + ('Kid-carrying spring horse shown as an enemy slot; each punch rewarded like 20 hp. ' if horse else '')
             + ('Best selection: clear rate, then checkpoint, then kills, then effective combo families, then fewer decisions.'
                if mode == 'combo_v5' else
                'Best selection: clear rate, then checkpoint, then kills, then combo coverage, then fewer decisions.'))
    path = group/'manifest.json'
    write(path, manifest)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--mode', choices=('combo_v2', 'combo_v3', 'combo_v4', 'combo_v5'), default='combo_v3')
    parser.add_argument('--horse', action='store_true', help='show the kid-carrying horse as an enemy and reward punching it')
    parser.add_argument('--init-from', type=Path, help='warm-start policy weights (fresh optimizer and step count)')
    parser.add_argument('--total-timesteps', type=int)
    parser.add_argument('--length-weight', type=float, default=0.0, help='combo_v5: max(1, w * pattern length) bonus factor')
    parser.add_argument('--clear-bonus', type=float, default=0.0, help='combo_v5: extra reward for clearing the level')
    parser.add_argument('--boss-scale', type=float, default=1.0, help='combo_v5: bonus multiplier while a boss is alive')
    parser.add_argument('--boss-hurt', type=float, default=0.0, help='combo_v5: penalty per health bar lost while a boss is alive')
    parser.add_argument('--prefix-bonus', type=float, default=0.0, help='combo_v5: partial credit for 7-input combo openings')
    parser.add_argument('--prefix-ladder', action='store_true', help='combo_v5: deeper openings pay more; finished combos keep it')
    parser.add_argument('--juggle-start', action='store_true', help='combo_v5 ladder: four landed As open a juggle')
    parser.add_argument('--stage-step', type=int, help='combo_v5: training transitions after which the --stage-* options apply')
    parser.add_argument('--stage-length-weight', type=float)
    parser.add_argument('--stage-prefix-bonus', type=float)
    parser.add_argument('--stage-prefix-ladder', action='store_true')
    parser.add_argument('--stage-clear-bonus', type=float)
    args = parser.parse_args()
    stage = None
    if args.stage_step:
        stage = {'step': args.stage_step}
        if args.stage_length_weight is not None: stage['combo_length_weight'] = args.stage_length_weight
        if args.stage_prefix_bonus is not None: stage['combo_prefix_bonus'] = args.stage_prefix_bonus
        if args.stage_prefix_ladder: stage['combo_prefix_ladder'] = True
        if args.stage_clear_bonus is not None: stage['combo_clear_bonus'] = args.stage_clear_bonus
    print(prepare(smoke=args.smoke, mode=args.mode, horse=args.horse, init_from=args.init_from, total=args.total_timesteps,
                  length_weight=args.length_weight, clear_bonus=args.clear_bonus, boss_scale=args.boss_scale, boss_hurt=args.boss_hurt, prefix_bonus=args.prefix_bonus, prefix_ladder=args.prefix_ladder, juggle_start=args.juggle_start, stage=stage))
