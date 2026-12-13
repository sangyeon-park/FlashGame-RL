"""Export a policy episode and record it with the original Ruffle renderer and PCM mixer.

  --export: run the checkpoint greedily in the training environment for one clock seed and save the
            frame-level key log (masks.json) and episode.json.
  record:   build the harness 'ruffle' SWF with that key log, run it in Ruffle web 0.6.0 on an ideal
            30 fps clock (the game's own getTimer frame limiter targets 33 ms frames in Flash Player;
            Ruffle's busy-loop heuristic would otherwise run it at the 60 fps header rate), check every
            traced frame against the headless engine running the exact same SWF, and mux the original
            sounds as mixed by Ruffle. No physics, timelines, art, effects or sound assets are replaced.
"""
import argparse
import base64
import hashlib
import json
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from games.dadnme.ruffle_trace import RUFFLE_WEB
from games.fancypants.runtime import ROOT, node_executable

def _ffmpeg():
    """ffmpeg from the FFMPEG environment variable or PATH; no machine-specific default."""
    import os, shutil
    return Path(os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg')


FFMPEG = _ffmpeg()
FPS = 30
WIDTH, HEIGHT = 720, 480


def export(output, checkpoint, seed, steps, sample_seed=None, stall_steps=450):
    import torch
    from tools.benchmark.verify_fancypants_ruffle import episode_masks
    output.mkdir(parents=True, exist_ok=True)
    clock, masks, info = episode_masks(seed, steps, checkpoint, sample_seed=sample_seed, stall_steps=stall_steps)
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    (output/'masks.json').write_text(json.dumps(masks), encoding='utf-8')
    meta = dict(seed=seed, clock_ms=clock, mask_frames=len(masks), episode=info, checkpoint=str(checkpoint), stall_steps=stall_steps,
                policy_actions='argmax' if sample_seed is None else f'sampled, torch seed {sample_seed}',
                policy_global_step=int(ckpt['global_step']), policy_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest())
    (output/'episode.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


def record(out, *, frames=None, tail=90, name='fancypants_original.mp4'):
    meta = json.loads((out/'episode.json').read_text())
    node = node_executable()
    subprocess.run([node, str(ROOT/'harness.cjs'), str(ROOT/'assets/FancyPants.swf'), str(out/'replay.swf'), 'ruffle',
                    str(out/'masks.json')], check=True)
    target = frames or (meta['mask_frames'] - 1 + tail)
    from games.fancypants.ruffle_trace import rng_seed
    # The replay SWF supplies its own keys; the engine runs the identical file with the same random() seed.
    result = subprocess.run([node, str(ROOT/'run_engine.cjs'), str(out/'replay.swf'), str(target + 2),
                             str(rng_seed(meta['clock_ms'])), '-'], capture_output=True, check=True)
    expected = result.stdout.decode().splitlines()[:target]
    (out/'js_trace.txt').write_text('\n'.join(expected)+'\n', encoding='utf-8', newline='\n')
    files = {'/movie.swf': ((out/'replay.swf').read_bytes(), 'application/x-shockwave-flash')}
    for f in RUFFLE_WEB.iterdir():
        if f.suffix in ('.js', '.wasm'):
            files['/ruffle/'+f.name] = (f.read_bytes(), 'application/wasm' if f.suffix == '.wasm' else 'text/javascript')
    options = dict(url='/movie.swf', autoplay='on', unmuteOverlay='hidden', splashScreen=False, letterbox='off', contextMenu='off',
                   openUrlMode='deny', publicPath='/ruffle/', polyfills=False, logLevel='info', maxExecutionDuration=120,
                   frameRate=FPS, preferredRenderer='wgpu-webgl')
    html = ('<!doctype html><html><head><meta charset="utf-8"><script src="/ruffle/ruffle.js"></script></head>'
            '<body style="margin:0;background:black"><script>window.player=RufflePlayer.newest().createPlayer();'
            f'player.style.width="{WIDTH}px";player.style.height="{HEIGHT}px";document.body.appendChild(player);'
            f'player.ruffle().load({json.dumps(options)});</script></body></html>')
    files['/'] = (html.encode(), 'text/html')

    class Files(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            data, kind = files.get(self.path.split('?')[0], (b'', 'text/plain'))
            self.send_response(200 if data else 404)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    http = ThreadingHTTPServer(('127.0.0.1', 0), Files)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    from playwright.sync_api import sync_playwright
    trace, console = [], []
    count, first_ms, audio_count, encoder = 0, None, 0, None
    raw, video = out/'ruffle_mixer.f32', out/'video_only.mp4'
    started = time.perf_counter()
    local = f'http://127.0.0.1:{http.server_port}/'
    try:
        with raw.open('w+b') as pcm, sync_playwright() as pw:
            browser = pw.chromium.launch(channel='chrome', headless=True, args=['--autoplay-policy=no-user-gesture-required',
                '--disable-background-timer-throttling', '--disable-renderer-backgrounding'])
            tab = browser.new_page(viewport=dict(width=WIDTH, height=HEIGHT), device_scale_factor=1)
            tab.add_init_script(f'window.rlSeedClock={int(meta["clock_ms"])};')
            tab.add_init_script(path=str(Path(__file__).with_name('fancypants_capture_clock.js')))
            tab.route('**/*', lambda route: route.continue_() if route.request.url.startswith(local) else route.abort())

            def on_console(message):
                m = re.search(r'(S\d+,\S*)', message.text)
                if m:
                    trace.append(m[1])
                elif len(console) < 300:
                    console.append(message.text)
            tab.on('console', on_console)
            tab.on('pageerror', lambda e: console.append('PAGEERROR '+str(e)))
            tab.goto(local)
            tab.wait_for_function('window.rlRaf.size>0', polling=50, timeout=90000)
            encoder = subprocess.Popen([str(FFMPEG), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                                        '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', '-', '-c:v', 'h264_nvenc', '-preset', 'p4',
                                        '-cq', '18', '-pix_fmt', 'yuv420p', str(video)], stdin=subprocess.PIPE)
            for iteration in range(target + 2000):
                before = len(trace)
                packet = tab.evaluate(f'() => {{rlAdvance(1000/{FPS}+0.00001);return rlRead(true);}}')
                for ch in packet['audio']:
                    if ch['rate'] != 44100:
                        raise AssertionError('Unexpected audio rate')
                    pcm.seek(round(ch['time']*44100)*8)
                    pcm.write(base64.b64decode(ch['pcm']))
                    audio_count += 1
                if len(trace) == before:
                    if first_ms is not None:
                        raise AssertionError(f'No Flash frame at capture iteration {iteration}, trace={len(trace)}')
                    if iteration % 50 == 0:
                        tab.wait_for_timeout(20)
                    continue
                if len(trace) != before + 1:
                    raise AssertionError(f'Skipped Flash frame: {before} -> {len(trace)}')
                index = len(trace) - 1
                if index < len(expected) and trace[index] != expected[index]:
                    raise AssertionError(f'Trace mismatch frame {index+1}:\n{expected[index]}\n{trace[index]}')
                if first_ms is None:
                    first_ms = packet['clock'] - 1000/FPS
                if not packet['png']:
                    raise AssertionError('No renderer canvas')
                png = base64.b64decode(packet['png'])
                if count in (0, 30, 450, target - 1):
                    (out/f'frame_{count:05d}.png').write_bytes(png)
                encoder.stdin.write(Image.open(BytesIO(png)).convert('RGB').resize((WIDTH, HEIGHT)).tobytes())
                count += 1
                if count % 900 == 0:
                    print(f'frames {count}/{target} game {count/FPS:.1f}s wall {time.perf_counter()-started:.1f}s audio chunks {audio_count}', flush=True)
                if count >= target:
                    break
            browser.close()
    finally:
        http.shutdown()
        if encoder:
            encoder.stdin.close()
            encoder.wait()
        (out/'ruffle_trace.txt').write_text('\n'.join(trace)+'\n', encoding='utf-8', newline='\n')
        (out/'console.txt').write_text('\n'.join(console), encoding='utf-8')
    if count != target:
        raise AssertionError(f'Incomplete video: {count}/{target}')
    final = out/name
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
    subprocess.run([str(FFMPEG), '-hide_banner', '-loglevel', 'error', '-y', '-i', str(video), '-i', str(wav), '-map', '0:v', '-map', '1:a',
                    '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-t', str(count/FPS), '-movflags', '+faststart', str(final)], check=True)
    report = dict(video=str(final), seed=meta['seed'], clock_ms=meta['clock_ms'], policy_global_step=meta.get('policy_global_step'),
                  policy_sha256=meta.get('policy_sha256'), episode=meta.get('episode'), frames=count, fps=FPS, seconds=count/FPS,
                  trace_frames=len(trace), trace_exact=trace[:target] == expected, audio_chunks=audio_count,
                  audio_peak=float(np.abs(samples).max()) if samples.size else 0.0,
                  audio='PCM output of the original Ruffle web 0.6.0 audio mixer on an ideal clock; reconstructed scheduling, not live device capture',
                  frame_rate_note='Ruffle frameRate=30: the SWF header says 60 fps, the game busy-waits for 33 ms per frame in Flash Player',
                  start_audio_offset_seconds=first_ms/1000, wall_seconds=time.perf_counter()-started)
    report['sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        (ROOT/'assets/FancyPants.swf', out/'replay.swf', out/'masks.json', out/'js_trace.txt', out/'ruffle_trace.txt', final)}
    (out/'recording.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--export', action='store_true')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--seed', type=int, default=10001)
    p.add_argument('--steps', type=int, default=9000)
    p.add_argument('--frames', type=int)
    p.add_argument('--tail', type=int, default=90)
    p.add_argument('--sample-seed', type=int, help='with --export: sample the policy with this torch seed (default: argmax)')
    p.add_argument('--stall-steps', type=int, default=450, help='with --export: 0 plays on without the stall cut')
    a = p.parse_args()
    out = a.output.resolve()
    if a.export:
        print(json.dumps(export(out, a.checkpoint, a.seed, a.steps, a.sample_seed, a.stall_steps), indent=2))
    else:
        print(json.dumps(record(out, frames=a.frames, tail=a.tail), indent=2), flush=True)


if __name__ == '__main__':
    main()
