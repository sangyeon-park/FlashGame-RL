"""Encode the full-episode recordings of each best checkpoint for the per-game READMEs.

Each source is one complete episode of the original game (see docs/media/README.md). The output is H.264/AAC MP4
sized for GitHub's video attachments (10 MB on free plans; default 9.5 MB): the encoder targets an average bit rate from the
episode length, so long episodes get fewer bits instead of being cut (the longest episodes are split into consecutive parts). Sources without a sound track are muxed with
the recorder's aligned WAV (the original game's sound) so it can be encoded at a lower bit rate; Pikachu Volleyball and
Flash QWOP WAVs are rebuilt from logged sound events with the original samples.
"""
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M = ROOT/'measurements'
# name: (video, external audio or None, options). Options: width (scaled output width), fps (output frame rate,
# lowered only where the full episode would otherwise not fit), parts (split one long episode into consecutive files).
SOURCES = {
    'walk-the-stork': (M/'walk_the_stork_full_episode_20261214/walk_the_stork_original.mp4', M/'walk_the_stork_full_episode_20261214/original_audio.wav',
                       {'parts': 8}),
    'struggling': (M/'struggling_best_readme_20261215/struggling_original.mp4', M/'struggling_best_readme_20261215/original_audio.wav', {}),
    'qwop-html': (M/'qwop_best_native_timer_20261016/qwop_native_audio.mp4', None, {}),
    'qwop-flash': (M/'qwop_flash_best_video_20261020/qwop_flash_best_fast_51_13s.mp4',
                   M/'qwop_flash_best_video_20261020/original_audio.wav', {}),
    'pikachu-volleyball': (M/'pikachu_best_readme_20261214/pikachu_original_silent.mp4',
                           M/'pikachu_best_readme_20261214/original_audio.wav', {'width': 432, 'parts': 2}),
    'clop': (M/'clop_video_20261101/ppo_web_speed2_best/clop_original.mp4', M/'clop_video_20261101/ppo_web_speed2_best/audio.wav', {}),
    'dadnme': (M/'dadnme_v5_ladder_best_ten_20261103/dadnme_clear_original.mp4', M/'dadnme_v5_ladder_best_ten_20261103/original_audio.wav', {'fps': 22.5}),
    'fancypants': (M/'fancypants_best_readme_20261214/s5/fancypants_original.mp4', M/'fancypants_best_readme_20261214/s5/original_audio.wav', {}),
    'ramen': (M/'ramen_video_20261109/best_10001_s1/ramen_original.mp4', M/'ramen_video_20261109/best_10001_s1/original_audio.wav', {'width': 500}),
    'mandu': (M/'mandu_video_20261109/best_10001_s1/mandu_original.mp4', M/'mandu_video_20261109/best_10001_s1/original_audio.wav', {'width': 500}),
    'nunbit': (M/'nunbit_video_20261109/best_10001_s1/nunbit_original.mp4', M/'nunbit_video_20261109/best_10001_s1/original_audio.wav', {'width': 600}),
    'jukrim': (M/'jukrim_video_20261109/best_10002_s2/jukrim_original.mp4', M/'jukrim_video_20261109/best_10002_s2/original_audio.wav', {'width': 550}),
    'gogi': (M/'gogi_video_20261110/best_10001_s1/gogi_original.mp4', M/'gogi_video_20261110/best_10001_s1/original_audio.wav', {'width': 400}),
    'lemonade': (M/'lemonade_video_20261110/best_10001_s1/lemonade_original.mp4', M/'lemonade_video_20261110/best_10001_s1/original_audio.wav', {'width': 400}),
}


def probe(ffmpeg, path):
    """Duration in seconds and the source audio bit rate in kbit/s (0 without an audio track)."""
    text = subprocess.run([ffmpeg, '-hide_banner', '-i', str(path)], capture_output=True, text=True).stderr
    h, m, s = text.split('Duration: ')[1].split(',')[0].split(':')
    audio = [line for line in text.splitlines() if 'Audio:' in line]
    kbps = int(audio[0].split(' kb/s')[0].rsplit(' ', 1)[1]) if audio else 0
    return int(h)*3600 + int(m)*60 + float(s), kbps


def encode_one(ffmpeg, video, audio, out, start, seconds, options, audio_rate, limit, name):
    kbps = int(min(limit*8*0.95/seconds/1000 - audio_rate, 2500))
    for _ in range(4):
        cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-ss', f'{start:.3f}', '-i', str(video)]
        cmd += ['-ss', f'{start:.3f}', '-i', str(audio), '-map', '0:v:0', '-map', '1:a:0'] if audio else ['-map', '0:v:0', '-map', '0:a:0']
        vf = [f"scale={options['width']}:-2:flags=lanczos"] if 'width' in options else []
        vf += [f"fps={options['fps']}"] if 'fps' in options else []
        cmd += ['-vf', ','.join(vf + ['format=yuv420p']), '-c:v', 'h264_nvenc', '-preset', 'p7', '-tune', 'hq', '-rc', 'vbr',
                '-multipass', 'fullres', '-spatial-aq', '1', '-aq-strength', '8', '-rc-lookahead', '32', '-bf', '3',
                '-b:v', f'{kbps}k', '-maxrate', f'{kbps*2}k', '-bufsize', f'{kbps*2}k', '-profile:v', 'high']
        cmd += ['-c:a', 'aac', '-b:a', f'{audio_rate}k', '-ar', '44100', '-ac', '2'] if audio else ['-c:a', 'copy']
        cmd += ['-t', f'{seconds:.3f}', '-movflags', '+faststart', str(out)]
        subprocess.run(cmd, check=True)
        size = out.stat().st_size
        if size <= limit:
            return kbps, size
        kbps = int(kbps*limit/size*0.95) - 4   # the encoder overshot: scale the video rate down and retry
    raise RuntimeError(f'{name}: {size} bytes is over {limit}')


def encode(ffmpeg, name, output, limit_mb, audio_kbps):
    video, audio, options = SOURCES[name]
    seconds, source_audio = probe(ffmpeg, video)
    # Some ffmpeg builds have no AAC decoder: a source track is copied as is, an external WAV is encoded.
    audio_rate = (audio_kbps if seconds < 120 else min(audio_kbps, 64)) if audio else source_audio
    parts = options.get('parts', 1)
    rows = []
    for part in range(parts):
        out = output/(f'{name}.mp4' if parts == 1 else f'{name}-part{part+1}.mp4')
        start, length = seconds*part/parts, seconds/parts
        kbps, size = encode_one(ffmpeg, video, audio, out, start, length, options, audio_rate, limit_mb*1000*1000, name)
        rows.append(dict(name=out.stem, source=str(video.relative_to(ROOT)),
                         audio=str(audio.relative_to(ROOT)) if audio else 'source track', start=round(start, 3),
                         seconds=round(length, 2), options=options, video_kbps=kbps, audio_kbps=audio_rate, bytes=size))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit-mb', type=float, default=9.5, help='size limit in MB (10^6 bytes)')
    parser.add_argument('--audio-kbps', type=int, default=96)
    parser.add_argument('--only', nargs='*')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.only or SOURCES:
        for row in encode(args.ffmpeg, name, args.output, args.limit_mb, args.audio_kbps):
            rows.append(row)
            print(json.dumps(row), flush=True)
    (args.output/'videos.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
