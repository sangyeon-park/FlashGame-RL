"""Prepare one fresh, exact-30m independent-court random-drop self-play study.

Preparation freezes sources and writes a reviewable manifest; it does not launch.
The existing bounded runtime.study launcher performs discarded preflight, fresh
reseeding, training, and original-start DuckLL best/final audits.
"""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil


def prepare():
    import torch
    from configs.schema import PPOConfig
    from envs.pikachu_volleyball.config import PikachuConfig
    from games.pikachu_volleyball.fetch import verify_assets, verify_duckll_assets
    from models.registry import build_model
    from runtime.model_hash import model_hash
    from runtime.paths import PROJECT_ROOT
    from runtime.snapshot import freeze_sources

    verify_assets()
    verify_duckll_assets()
    node = os.environ.get('FLASHGAME_NODE') or shutil.which('node')
    if not node:
        raise FileNotFoundError('Node.js is required before preparing the study')
    cfg = PPOConfig(model='pikachu_independent_courts', learning_rate=1e-4,
        num_envs=250, num_steps=125, num_minibatches=250, update_epochs=2,
        gamma=.99, gae_lambda=.95, hidden_size=512, layer_norm=False,
        seed=2, observation_dim=36, action_dim=18, eval_interval=100)
    env = PikachuConfig(opponent='current_selfplay', random_ball_x=True,
        initial_jitter=False, duckll_sampling='uniform', duckll_match_training=False,
        eval_opponent='duckll13', eval_batch_profiles=True)
    cfg.validate()
    env.validate()
    total = 30_000_000
    assert total % cfg.batch_size == 0
    assert cfg.batch_size == 31_250
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.to_dict())
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    group = PROJECT_ROOT / 'measurements' / ('pikachu_ppo_independent_selfplay_' + stamp)
    output = PROJECT_ROOT / 'runs/pikachu-volleyball' / ('ppo_independent_selfplay30m_randomx_seed2_' + stamp)
    group.mkdir(parents=True, exist_ok=False)
    source = group / 'source'
    hashes = freeze_sources(source)
    runtime_bin = group / 'runtime_bin'
    runtime_bin.mkdir()
    pinned = runtime_bin / 'node.exe'
    shutil.copy2(node, pinned)
    initialization = model_hash(model)
    manifest = dict(generic_rollout=True, fresh_only=True, project_root=str(PROJECT_ROOT),
        group=str(group), baseline=str(PROJECT_ROOT / 'runs/pikachu-volleyball/ppo_duckll_independent50m_seed1_20261019_165503'),
        initial_model_sha256=initialization, final_audit_matches=260,
        jobs=[dict(source_root=str(source), output=str(output), config=cfg.to_dict(),
                   env_config=env.to_dict(), requested_total_timesteps=total)],
        collection_semantics=dict(physical_worlds=125, learner_streams=250,
            learners_per_world=2, frames_per_rollout=125, batch_size=cfg.batch_size,
            samples_per_court_per_rollout=15_625, court_minibatch_size=125,
            optimizer_steps_per_court_per_rollout=250, total_rollouts=960,
            total_learner_transitions=total, transitions_per_court=15_000_000,
            total_physical_frames=15_000_000, timeout_rewards=[-1,-1],
            training_policy='Left current model versus right current model only; independent parameters and AdamW states. No frozen opponents, pool, rules bots, or curriculum in training. Ordinary separate-stream GAE before court-local PPO updates.'),
        start_distribution=dict(scope='Each initial and autoreset training rally',
            ball_x='Seeded discrete uniform integer in [20,432], inclusive',
            ball_y=0, ball_vx=0, ball_vy=1, player_positions=[36,396],
            history='previous/previousPrevious ball x/y initialized to the sampled start',
            upstream_physics_modified=False),
        evaluation_scope='Original-start DuckLL13 full 15-point matches, both physical courts; selection only, never used as training data or curriculum. 26 matches every100rollouts plus final. best/final each260serve-cross matches.',
        initialization='Fresh seed2, no checkpoint/optimizer/RNG transfer. Preflight is discarded and reseeded.',
        stop_policy='Exactly one requested30m run, then final audits and stop; no automatic resume, extension, retraining or phase transition.',
        pinned_node=dict(source=str(node), executable=str(pinned),
            sha256=hashlib.sha256(pinned.read_bytes()).hexdigest()),
        launch_ownership='WMI hidden supervisor outside inherited Codex job; existing12GiB process job and workspace mutex retained.')
    preview = dict(model=str(model), parameter_count=sum(p.numel() for p in model.parameters()),
        initial_model_sha256=initialization, config=cfg.to_dict(), env_config=env.to_dict(),
        collection_semantics=manifest['collection_semantics'])
    def write(path, value):
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    write(group / 'manifest.json', manifest)
    write(group / 'source_manifest.json', hashes)
    write(group / 'preview.json', preview)
    validation = group / 'validation'
    validation.mkdir()
    for name in ('test_pikachu_random_selfplay.py', 'test_pikachu_independent_courts.py', 'test_pikachu_selfplay.py'):
        shutil.copy2(PROJECT_ROOT / 'tests' / name, validation / name)
    for name in ('pikachu_selfplay_independent_regression_20261021.log', 'pikachu_random_start_pipeline_regression_20261021.log'):
        shutil.copy2(PROJECT_ROOT / 'measurements' / name, validation / name)
    helper = """import datetime,json,os,pathlib,runpy,sys
import win32api,win32job
group=pathlib.Path(__file__).resolve().parent
manifest=json.loads((group/'manifest.json').read_text(encoding='utf-8'))
sys.path.insert(0,str(group/'source'))
os.chdir(manifest['project_root'])
os.environ['FLASHGAME_NODE']=str(group/'runtime_bin/node.exe')
os.environ['PYTHONIOENCODING']='utf-8'
sys.stdout=(group/'launcher.stdout.log').open('x',encoding='utf-8',buffering=1)
sys.stderr=(group/'launcher.stderr.log').open('x',encoding='utf-8',buffering=1)
inside=win32job.IsProcessInJob(win32api.GetCurrentProcess(),None)
proof=dict(pid=os.getpid(),parent_pid=os.getppid(),at=datetime.datetime.now().astimezone().isoformat(),outside_inherited_job=not inside)
(group/'launcher_ownership.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
if inside:raise RuntimeError('Supervisor still belongs to inherited job; refusing launch')
sys.argv=['runtime.study','--manifest',str(group/'manifest.json')]
runpy.run_module('runtime.study',run_name='__main__')
"""
    (group / 'launch_detached.py').write_text(helper, encoding='utf-8')
    pointer = dict(group=str(group), output=str(output), manifest=str(group / 'manifest.json'))
    write(PROJECT_ROOT / 'measurements/pikachu_prepared_selfplay.json', pointer)
    print(json.dumps(dict(**pointer, preview=preview, source_file_count=len(hashes)), indent=2))


if __name__ == '__main__':
    prepare()
