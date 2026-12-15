"""Record Walk the Stork or Struggling in the original game with Ruffle web, frame by frame.

  stork:      the instrumented Walk the Stork SWF from play_game.py asks this process for the policy's
              actions from the actual in-game state (no state injection) and plays them in its own
              physics; frames on which the game waits for the answer are not encoded.
  struggling: the replay SWF built by replay_struggling.py (recorded greedy inputs and map draws on
              the original game code); its engine log is checked with replay_struggling's verifier.
              Date runs with the clock: the game drops score changes when Date and getTimer drift apart.

Both run in Ruffle web 0.6.0 in headless Chrome on an ideal 30 fps clock. Frames come from Ruffle's
renderer canvas and the sound from Ruffle's own mixer (reconstructed scheduling, not a device capture).
No art, effects, physics or sounds are replaced.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import numpy as np
from PIL import Image

from runtime.paths import PROJECT_ROOT

RUFFLE_WEB = PROJECT_ROOT/'.proof-deps/ruffle-web-0.6.0/pkg/package'
CLOCK = Path(__file__).with_name('fancypants_capture_clock.js')
FPS = 30
# Ruffle web logs through console.log('%cINFO%c <source>%c <message>', <three CSS styles>).
STYLED = re.compile(r'^%c\S+%c \S+%c (.*?) color: whitesmoke; background: #444 color: gray; '
                    r'font-style: italic color: inherit$', re.S)


def _ffmpeg():
    """ffmpeg from the FFMPEG environment variable or PATH; no machine-specific default."""
    return Path(os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg')


def stork_policy(checkpoint, buffer_steps):
    """Answer the play_game.py bridge: greedy actions planned from the state the game sent."""
    import torch
    from configs.schema import EnvConfig
    from envs.walk_the_stork.env import observations
    from games.walk_the_stork.simulator.physics import transition
    from models.mlp import build_model
    from tools.benchmark.play_game import decode, encode
    torch.set_num_threads(1)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    env_cfg = EnvConfig(**ck['env_config'])
    model = build_model(ck['config']).eval()
    model.load_state_dict(ck['model_state_dict'])

    def answer(query):
        frame = int(query['frame'][0])
        state = torch.tensor([[decode(query[k][0]) for k in ('b', 'v', 'q')]], dtype=torch.float64)
        actions, angles, velocities, scales = [], [], [], []
        with torch.no_grad():
            for _ in range(buffer_steps):
                b, v, q = state[0].tolist()
                action = int(model(observations(state, env_cfg.observation_divisor))[0].argmax().item())
                state, terminated = transition(state, torch.tensor([action]))
                actions.append(str(action)); angles.append(encode(b)); velocities.append(encode(v)); scales.append(encode(q))
                if terminated.item():
                    break
        return urlencode(dict(ok=1, frame=frame, actions=''.join(actions), angles='|'.join(angles),
                              velocities='|'.join(velocities), scales='|'.join(scales))).encode()
    return answer, ck


def record(out, swf, size, *, parameters=None, policy=None, token=None, frame_pattern=None, frames=None,
           tail=0, stop_pattern=None, pin_date=True, name='original.mp4'):
    """Play `swf` in Ruffle web and encode one video frame per game frame.

    frame_pattern: a console line matching it marks a new game frame; ticks without one (the game is
    waiting for the policy) are not encoded. Without it every tick is a frame.
    pin_date: an argument-less `new Date` stays at the seed time instead of running with the clock.
    """
    ffmpeg = _ffmpeg()
    width, height = size
    files = {'/movie.swf': (Path(swf).read_bytes(), 'application/x-shockwave-flash')}
    for f in RUFFLE_WEB.iterdir():
        if f.suffix in ('.js', '.wasm'):
            files['/ruffle/'+f.name] = (f.read_bytes(), 'application/wasm' if f.suffix == '.wasm' else 'text/javascript')
    requests = [0]

    class Files(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == '/action' and policy:
                query = parse_qs(url.query)
                data, kind = (policy(query), 'application/x-www-form-urlencoded') if query['token'][0] == token else (b'', '')
                requests[0] += 1
            else:
                data, kind = files.get(url.path, (b'', 'text/plain'))
            self.send_response(200 if data else 404)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    http = ThreadingHTTPServer(('127.0.0.1', 0), Files)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    local = f'http://127.0.0.1:{http.server_port}/'
    # The policy bridge asks http://127.0.0.1:<pqnPort>/action: this same origin.
    parameters = {k: (str(http.server_port) if k == 'pqnPort' else v) for k, v in (parameters or {}).items()}
    options = dict(url='/movie.swf', autoplay='on', unmuteOverlay='hidden', splashScreen=False, letterbox='off',
                   contextMenu='off', openUrlMode='deny', publicPath='/ruffle/', polyfills=False, logLevel='info',
                   maxExecutionDuration=120, frameRate=FPS, preferredRenderer='wgpu-webgl', parameters=parameters)
    files['/'] = (('<!doctype html><html><head><meta charset="utf-8"><script src="/ruffle/ruffle.js"></script></head>'
                   '<body style="margin:0;background:black"><script>window.player=RufflePlayer.newest().createPlayer();'
                   f'player.style.width="{width}px";player.style.height="{height}px";document.body.appendChild(player);'
                   f'player.ruffle().load({json.dumps(options)});</script></body></html>').encode(), 'text/html')
    from playwright.sync_api import sync_playwright
    console, marks = [], 0
    count, first_ms, audio_count, encoder, stopped_at = 0, None, 0, None, None
    raw, video = out/'ruffle_mixer.f32', out/'video_only.mp4'
    started = time.perf_counter()
    frame_re = re.compile(frame_pattern) if frame_pattern else None
    try:
        with raw.open('w+b') as pcm, sync_playwright() as pw:
            browser = pw.chromium.launch(channel='chrome', headless=True, args=['--autoplay-policy=no-user-gesture-required',
                '--disable-background-timer-throttling', '--disable-renderer-backgrounding'])
            tab = browser.new_page(viewport=dict(width=width, height=height), device_scale_factor=1)
            tab.add_init_script(f'window.rlSeedClock=0;window.rlPinDate={str(pin_date).lower()};')
            tab.add_init_script(path=str(CLOCK))
            tab.route('**/*', lambda route: route.continue_() if route.request.url.startswith(local) else route.abort())

            def on_console(message):
                nonlocal marks
                styled = STYLED.match(message.text)
                text = styled[1] if styled else message.text
                console.append(text)
                if frame_re and frame_re.search(text):
                    marks += 1
            tab.on('console', on_console)
            tab.on('pageerror', lambda e: console.append('PAGEERROR '+str(e)))
            tab.goto(local)
            tab.wait_for_function('window.rlRaf.size>0', polling=50, timeout=90000)
            encoder = subprocess.Popen([str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt',
                                        'rgb24', '-s', f'{width}x{height}', '-r', str(FPS), '-i', '-', '-c:v', 'h264_nvenc',
                                        '-preset', 'p4', '-cq', '18', '-pix_fmt', 'yuv420p', str(video)], stdin=subprocess.PIPE)
            idle = 0
            while True:
                before = marks
                packet = tab.evaluate(f'() => {{rlAdvance(1000/{FPS}+0.00001);return rlRead(true);}}')
                for ch in packet['audio']:
                    pcm.seek(round(ch['time']*ch['rate'])*8)
                    pcm.write(base64.b64decode(ch['pcm']))
                    audio_count += 1
                if frame_re and marks == before and stopped_at is None:
                    # Waiting for the game to start or for the policy's answer: give the request real time.
                    idle += 1
                    tab.wait_for_timeout(5)
                    if idle > 20000:
                        raise RuntimeError('The game stopped producing frames')
                    continue
                idle = 0
                if first_ms is None:
                    first_ms = packet['clock'] - 1000/FPS
                if not packet['png']:
                    raise AssertionError('No renderer canvas')
                png = base64.b64decode(packet['png'])
                if count in (0, 300) or count % 1800 == 0:
                    (out/f'frame_{count:05d}.png').write_bytes(png)
                encoder.stdin.write(Image.open(BytesIO(png)).convert('RGB').resize((width, height)).tobytes())
                count += 1
                if count % 900 == 0:
                    print(f'frames {count} game {count/FPS:.1f}s wall {time.perf_counter()-started:.1f}s '
                          f'requests {requests[0]}', flush=True)
                if stopped_at is None and ((frames and count >= frames) or
                                           (stop_pattern and any(stop_pattern in line for line in console[-50:]))):
                    stopped_at = count
                if stopped_at is not None and count >= stopped_at + tail:
                    break
            browser.close()
    finally:
        http.shutdown()
        if encoder:
            encoder.stdin.close()
            encoder.wait()
        (out/'console.txt').write_text('\n'.join(console)+'\n', encoding='utf-8', newline='\n')
    samples = np.fromfile(raw, dtype='<f4').reshape(-1, 2)
    first_sample, sample_count = round(first_ms/1000*44100), round(count/FPS*44100)
    trimmed = np.zeros((sample_count, 2), np.float32)
    part = samples[first_sample:first_sample + sample_count]
    trimmed[:len(part)] = part
    wav = out/'original_audio.wav'
    with wave.open(str(wav), 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes((np.clip(trimmed, -1, 1)*32767).astype('<i2').tobytes())
    final = out/name
    subprocess.run([str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-y', '-i', str(video), '-i', str(wav), '-map', '0:v',
                    '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-t', str(count/FPS), '-movflags', '+faststart',
                    str(final)], check=True)
    return dict(video=str(final), frames=count, fps=FPS, seconds=count/FPS, audio_chunks=audio_count,
                audio_peak=float(np.abs(samples).max()) if samples.size else 0.0, policy_requests=requests[0],
                audio='PCM output of the original Ruffle web 0.6.0 audio mixer on an ideal clock; reconstructed scheduling, '
                      'not live device capture', wall_seconds=time.perf_counter()-started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('game', choices=('stork', 'struggling'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, help='stork: the policy to play')
    p.add_argument('--frames', type=int, help='stork: stop after this many game frames (default: the whole episode)')
    p.add_argument('--buffer-steps', type=int, default=300, help='stork: actions planned per request')
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.game == 'stork':
        from tools.benchmark.play_game import build
        if not (out/'pqn_online.swf').exists():
            build(out)
        policy, ck = stork_policy(a.checkpoint, a.buffer_steps)
        token = secrets.token_hex(16)
        report = record(out, out/'pqn_online.swf', (550, 400), policy=policy, token=token,
                        parameters=dict(pqnAutoStart='1', pqnProfile='0', pqnPort='0', pqnToken=token),
                        frame_pattern=r'^PQN_EXACT,', frames=a.frames, stop_pattern=';no;', tail=60,
                        name='walk_the_stork_original.mp4')
        log = (out/'console.txt').read_text(encoding='utf-8').splitlines()
        report.update(checkpoint=str(a.checkpoint), checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                      global_step=int(ck['global_step']), game_frames=sum(line.startswith('PQN_EXACT,') for line in log),
                      faults=sum('PQN_FAULT' in line for line in log), replans=sum('PQN_REPLAN' in line for line in log),
                      mode='greedy policy on the actual in-game state; the game waits while an answer is pending')
    else:
        from tools.benchmark.replay_struggling import verify_engine
        record_json = json.loads((out/'replay.json').read_text(encoding='utf-8'))
        report = record(out, out/'pqn_episode.swf', (640, 480), stop_pattern='REPLAY_ENDING_SCREEN', tail=150,
                        pin_date=False,
                        name='struggling_original.mp4')
        report['verification'] = {k: v for k, v in verify_engine(record_json, out/'console.txt').items()
                                  if k not in ('errors', 'flash_sound_positions_ms')}
    (out/'recording.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
