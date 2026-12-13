"""Record a Korean flash game episode as video with the original Ruffle renderer and sound mixer.

The episode (a policy checkpoint in the training environment, or the scripted bot) becomes its mouse /
key event schedule; tools/benchmark/verify_kflash_ruffle.verify then plays the harness SWF (the original
SWF plus one invisible tracing clip) in Ruffle web 0.6.0 on the ideal clock with those events and checks
every traced frame against the headless training engine. During that same Ruffle run every tick's
canvas (PNG) and the PCM output of Ruffle's own audio mixer are captured and muxed: no art, animation,
effect, sound or game logic is replaced.

  python -m tools.benchmark.record_kflash_ruffle --game nunbit --checkpoint runs/nunbit/.../best.pt \\
      --seed 10001 --sample-seed 1 --output measurements/nunbit_video_X
  python -m tools.benchmark.record_kflash_ruffle --game lemonade --bot --output measurements/lemonade_video_X

One video frame per player tick (game frame rate). A tick in which Ruffle runs no frame (stream sound
sync, see ruffle_mouse.run allow_holds) repeats the previous picture, so picture and sound stay aligned.
"""
import argparse
import base64
from io import BytesIO
import hashlib
import json
from pathlib import Path
import subprocess
import time
import wave

import numpy as np
from PIL import Image

from games.kflash.runtime import GAMES_DIR, game_info
from tools.benchmark.verify_kflash_ruffle import bot_episode, episode_and_verify, policy_episode

def _ffmpeg():
    """ffmpeg from the FFMPEG environment variable or PATH; no machine-specific default."""
    import os, shutil
    return Path(os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg')


FFMPEG = _ffmpeg()
RATE = 44100


class Recorder:
    """on_packet sink: PNG per tick from tick 0 to `ticks` into ffmpeg, PCM chunks into a sparse float file."""

    def __init__(self, out, fps, ticks, scale):
        self.out, self.fps, self.ticks, self.scale = out, fps, ticks, scale
        self.raw = out/'ruffle_mixer.f32'
        self.encoder = self.pcm = None
        self.reset()

    def reset(self):
        """Start over (verify retries a Ruffle run that launched on another tick than training)."""
        if self.pcm:
            self.pcm.close()
        if self.encoder:
            self.encoder.stdin.close()
            self.encoder.wait()
        self.pcm = self.raw.open('w+b')
        self.video = self.out/'video_only.mp4'
        self.encoder = None
        self.frames = 0
        self.first_clock_ms = None
        self.audio_chunks = 0
        self.size = None

    def __call__(self, tick, packet):
        for ch in packet.get('audio') or []:
            if ch['rate'] != RATE:
                raise AssertionError(f"unexpected audio rate {ch['rate']}")
            self.pcm.seek(round(ch['time']*RATE)*8)
            self.pcm.write(base64.b64decode(ch['pcm']))
            self.audio_chunks += 1
        if tick is None or self.frames >= self.ticks:
            return
        if not packet.get('png'):
            raise AssertionError('no renderer canvas')
        image = Image.open(BytesIO(base64.b64decode(packet['png']))).convert('RGB')
        if self.encoder is None:
            # Even dimensions for yuv420p.
            self.size = (image.width - image.width % 2, image.height - image.height % 2)
            self.encoder = subprocess.Popen([str(FFMPEG), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                                             '-s', f'{self.size[0]}x{self.size[1]}', '-r', str(self.fps), '-i', '-', '-c:v', 'h264_nvenc',
                                             '-preset', 'p5', '-cq', '18', '-pix_fmt', 'yuv420p', str(self.video)], stdin=subprocess.PIPE)
            # Video tick 0 shows the frame that ran during that tick: it started one tick earlier.
            self.first_clock_ms = packet['clock'] - 1000/self.fps
        if image.size != self.size:
            image = image.crop((0, 0, *self.size))
        if self.frames in (0, self.ticks // 2, self.ticks - 1):
            image.save(self.out/f'frame_{self.frames:05d}.png')
        self.encoder.stdin.write(image.tobytes())
        self.frames += 1

    def finish(self, name):
        self.pcm.close()
        if self.encoder:
            self.encoder.stdin.close()
            self.encoder.wait()
        if self.frames != self.ticks:
            raise AssertionError(f'incomplete video: {self.frames}/{self.ticks}')
        samples = np.fromfile(self.raw, dtype='<f4').reshape(-1, 2)
        first, count = round(self.first_clock_ms/1000*RATE), round(self.frames/self.fps*RATE)
        trimmed = np.zeros((count, 2), np.float32)
        part = samples[first:first + count]
        trimmed[:len(part)] = part
        wav = self.out/'original_audio.wav'
        with wave.open(str(wav), 'wb') as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes((np.clip(trimmed, -1, 1)*32767).astype('<i2').tobytes())
        final = self.out/name
        subprocess.run([str(FFMPEG), '-hide_banner', '-loglevel', 'error', '-y', '-i', str(self.video), '-i', str(wav), '-map', '0:v', '-map', '1:a',
                        '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-t', str(self.frames/self.fps), '-movflags', '+faststart', str(final)], check=True)
        self.raw.unlink()
        self.video.unlink()
        return final, float(np.abs(trimmed).max()) if trimmed.size else 0.0


def record(game, make_episode, out, *, tail_seconds=2.0, scale=2, name=None):
    info = game_info(game)
    out.mkdir(parents=True, exist_ok=True)
    fps = info['fps']
    tail = round(tail_seconds*fps)
    sync = info.get('sync_frame', 0)
    sink = Recorder(out, fps, 0, scale)

    def make():
        # Video length follows the episode (it is regenerated if Ruffle launches on another tick).
        episode = make_episode()
        sink.ticks = episode['frames'] - (episode['sync_env_frame'] if sync else 1) + tail
        return episode
    started = time.time()
    try:
        episode, report = episode_and_verify(game, make, out, tail=tail, on_packet=sink, capture_audio=True, scale=scale)
    finally:
        if sink.encoder and sink.encoder.poll() is None and sink.frames != sink.ticks:
            sink.encoder.stdin.close()
            sink.encoder.wait()
    final, peak = sink.finish(name or f'{game}_original.mp4')
    recording = dict(video=str(final), game=game, title=info['title'], fps=fps, frames=sink.frames, seconds=sink.frames/fps,
                     training_launch=report['training_launch'], launch_attempts=report['ruffle_launch'].get('launch_attempts'),
                     episode_launch_ticks=report.get('episode_launch_ticks'), regenerated_for_launch=report.get('regenerated_for_launch'),
                     size=list(sink.size), device_scale=scale, tail_ticks=tail,
                     trace_identical=report['identical'], identical_through_episode=report['identical_through_episode'],
                     first_difference=report['first_difference'],
                     hold_ticks=len(report['ruffle_launch'].get('hold_after_lines', [])), audio_chunks=sink.audio_chunks, audio_peak=peak,
                     audio='PCM output of the original Ruffle web 0.6.0 audio mixer on the ideal clock (scheduled buffers), not a device capture',
                     video_note='one picture per player tick from the sync frame; the harness clip that writes the trace has no graphics',
                     episode={k: v for k, v in episode.items() if k not in ('schedule', 'actions')}, wall_seconds=time.time()-started)
    recording['sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           (GAMES_DIR/info['swf'], out/'trace.swf', out/'schedule.json', out/'ruffle_trace.txt', final)}
    (out/'recording.json').write_text(json.dumps(recording, indent=2, ensure_ascii=False), encoding='utf-8')
    if not report['training_launch']:
        raise AssertionError(f"Ruffle never launched on the episode's tick {report.get('episode_launch_ticks')}: {report['ruffle_launch']}")
    if not report['identical_through_episode']:
        raise AssertionError(f"Ruffle trace differs from the engine at line {report['first_difference']}; see {out}")
    return recording


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--game', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bot', action='store_true')
    p.add_argument('--jitter', type=float, default=0.0)
    p.add_argument('--bot-seed', type=int, default=1)
    p.add_argument('--bot-options', type=json.loads, default=None)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--seed', type=int, default=10001)
    p.add_argument('--sample-seed', type=int, help='sample the policy with this torch seed (default: argmax)')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--tail-seconds', type=float, default=2.0)
    p.add_argument('--scale', type=int, default=2, help='device pixel ratio of the Ruffle page (render resolution multiplier)')
    a = p.parse_args()
    if a.bot == bool(a.checkpoint):
        p.error('choose --bot or --checkpoint')
    make = ((lambda: bot_episode(a.game, a.jitter, a.bot_seed, a.seed, a.bot_options, a.max_steps or 5000)) if a.bot
            else (lambda: policy_episode(a.game, a.checkpoint, a.seed, a.sample_seed, a.max_steps or game_info(a.game)['max_steps'])))
    print(json.dumps(record(a.game, make, a.output.resolve(), tail_seconds=a.tail_seconds, scale=a.scale), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
