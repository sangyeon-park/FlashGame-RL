"""Check a Korean flash game episode frame by frame against Ruffle web 0.6.0.

An episode (scripted bot from games/<game>/bot.cjs, or a policy checkpoint in the training environment)
is turned into its mouse-event schedule; the harness SWF (games/kflash/harness.cjs: the original SWF plus
one tracing clip) is then played by the headless engine and by Ruffle web on the ideal clock with the
same synthetic pointer events, and every per-frame state line is compared.

  python -m tools.benchmark.verify_kflash_ruffle --game ramen --bot --output measurements/ramen_parity_X
  python -m tools.benchmark.verify_kflash_ruffle --game ramen --checkpoint runs/ramen/.../best.pt --seed 10001 --output ...
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from games.kflash.runtime import GAMES_DIR, ROOT as KFLASH, game_info, node_executable

PROJECT = KFLASH.parents[1]


def bot_episode(game, jitter=0.0, bot_seed=1, seed=1, options=None):
    opts = dict(options or {}, jitter=float(jitter), botSeed=int(bot_seed))
    script = (f"const {{KFlashEnv}}=require('./games/kflash/env_core.cjs');const g=require('./games/{game}/game.cjs');"
              f"const b=require('./games/{game}/bot.cjs');const env=new KFlashEnv(g,{{seed:{int(seed)},logEvents:true,maxSteps:5000}});"
              f"const r=b.playEpisode(env,{json.dumps(opts)});"
              "process.stdout.write(JSON.stringify({seed:env.seed,frames:env.frames,sync_env_frame:env.syncFrame,schedule:env.schedule(),score:r.status.score,"
              "success:r.status.success,steps:r.actions.length,actions:r.actions}));")
    out = subprocess.run([node_executable(), '-e', script], cwd=PROJECT, check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def policy_episode(game, checkpoint, seed, sample_seed=None, max_steps=2000):
    import torch
    from envs.kflash.config import KFlashConfig
    from envs.kflash.env import KFlashBatch
    from models.mlp import build_model
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = build_model(ckpt['config']).eval()
    model.load_state_dict(ckpt['model_state_dict'])
    env = KFlashBatch(KFlashConfig(game=game, workers=1, max_episode_steps=max_steps), 1, 'cpu', autoreset=False)
    generator = torch.Generator().manual_seed(sample_seed) if sample_seed is not None else None
    actions = []
    try:
        obs = env.reset(options=dict(seeds=[seed]))
        with torch.no_grad():
            for _ in range(max_steps):
                logits = model(obs)
                a = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)[:, 0] if generator else logits.argmax(-1)
                actions.append(int(a[0]))
                r = env.step(a)
                if bool(r.terminated[0] | r.truncated[0]):
                    break
                obs = r.obs
        ep = env.events(0)
        ep.update(score=float(r.episode_score[0]), success=bool(r.episode_success[0]), steps=len(actions), actions=actions,
                  checkpoint=str(checkpoint), policy_global_step=int(ckpt.get('global_step', -1)),
                  policy_actions='argmax' if sample_seed is None else f'sampled, torch seed {sample_seed}')
        return ep
    finally:
        env.close()


def engine_run(swf, ticks, schedule_file, out, sync, seed, launch_ticks, imports_file, date_mode):
    subprocess.run([node_executable(), str(KFLASH/'run_engine.cjs'), str(swf), str(ticks), str(schedule_file), str(out),
                    str(sync), str(seed), str(launch_ticks), str(imports_file or '-'), date_mode], cwd=PROJECT, check=True)


def verify(game, episode, output, *, tail=60):
    from games.kflash.ruffle_mouse import run as ruffle_run
    output.mkdir(parents=True, exist_ok=True)
    node = node_executable()
    info = game_info(game)
    swf = output/'trace.swf'
    subprocess.run([node, str(KFLASH/'harness.cjs'), game, str(swf)], cwd=PROJECT, check=True, capture_output=True)
    (output/'schedule.json').write_text(json.dumps(episode['schedule']), encoding='utf-8')
    sync = info.get('sync_frame', 0)
    date_mode = info.get('date_mode', 'pinned')
    remote = {url: (GAMES_DIR/rel).read_bytes() for url, rel in info.get('remote_files', {}).items()}
    imports_file = None
    if remote:
        imports_file = output/'imports.json'
        imports_file.write_text(json.dumps({url: str(GAMES_DIR/rel) for url, rel in info['remote_files'].items()}), encoding='utf-8')
    ticks = episode['frames'] - (episode['sync_env_frame'] if sync else 1) + tail
    started = time.time()
    # Ruffle first: with a running page clock the engine needs Ruffle's launch (ticks spent loading).
    run_info = {}
    lines, console = ruffle_run(swf.read_bytes(), ticks, episode['schedule'], seed_clock=episode.get('seed', 1), sync_frame=sync,
                                remote_files=remote, pin_date=date_mode == 'pinned', load_wait_ms=60 if remote else 10, info=run_info)
    launch = 0
    if 'timer_field' in info and lines:
        # getTimer() on the first traced line, engine at launch 0 vs Ruffle -> whole ticks of launch.
        engine_run(swf, 1, output/'schedule.json', output/'engine_probe.txt', sync, episode.get('seed', 1), 0, imports_file, date_mode)
        probe = (output/'engine_probe.txt').read_text(encoding='utf-8').splitlines()[0]
        tick_ms = 1000/info['fps'] + 0.00001
        g_engine = float(probe.split(',')[info['timer_field']])
        g_ruffle = float(lines[0].split(',')[info['timer_field']])
        launch = round((g_ruffle - g_engine)/tick_ms)
    engine_run(swf, ticks, output/'schedule.json', output/'engine_trace.txt', sync, episode.get('seed', 1), launch, imports_file, date_mode)
    expected = (output/'engine_trace.txt').read_text(encoding='utf-8').splitlines()
    (output/'ruffle_trace.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
    (output/'console.txt').write_text('\n'.join(console)+'\n', encoding='utf-8')
    first = next((i for i, (a, b) in enumerate(zip(expected, lines)) if a != b), None)
    if first is None and len(expected) != len(lines):
        first = min(len(expected), len(lines))
    episode_ticks = ticks - tail
    report = dict(game=game, title=info['title'], ticks=ticks, sync_frame=sync, clock_ms=episode.get('seed', 1), engine_lines=len(expected), ruffle_lines=len(lines),
                  date_mode=date_mode, launch_ticks=launch, ruffle_launch=run_info,
                  identical=expected == lines, first_difference=first, episode_frames=episode['frames'],
                  # Trace lines up to the last episode frame; the tail after it may diverge where the game
                  # waits for a sound to finish (onSoundComplete), which the silent engine never reports.
                  episode_ticks=episode_ticks, identical_through_episode=first is None or first >= episode_ticks,
                  events=sum(len(v) for v in episode['schedule'].values()),
                  episode={k: v for k, v in episode.items() if k not in ('schedule',)},
                  ruffle='Ruffle web 0.6.0, headless Chrome, ideal clock (one frame per tick), synthetic primary-pointer events on the canvas',
                  wall_seconds=time.time()-started,
                  sha256={'original.swf': hashlib.sha256((GAMES_DIR/info['swf']).read_bytes()).hexdigest(),
                          'trace.swf': hashlib.sha256(swf.read_bytes()).hexdigest()})
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--game', default='ramen')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bot', action='store_true')
    p.add_argument('--jitter', type=float, default=0.0, help='with --bot: fraction of random decisions')
    p.add_argument('--bot-seed', type=int, default=1)
    p.add_argument('--bot-options', type=json.loads, default=None, help='with --bot: JSON options for the game bot')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--seed', type=int, default=10001)
    p.add_argument('--sample-seed', type=int)
    p.add_argument('--tail', type=int, default=60)
    a = p.parse_args()
    if a.bot == bool(a.checkpoint):
        p.error('choose --bot or --checkpoint')
    episode = (bot_episode(a.game, a.jitter, a.bot_seed, a.seed, a.bot_options) if a.bot
               else policy_episode(a.game, a.checkpoint, a.seed, a.sample_seed))
    report = verify(a.game, episode, a.output.resolve(), tail=a.tail)
    print(json.dumps({k: v for k, v in report.items() if k != 'episode'}, indent=2))
    if not report['identical_through_episode']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
