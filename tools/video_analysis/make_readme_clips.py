"""Cut the short looping clips shown in the README grid from the recorded best-model videos.

Each clip is a span of one original-game recording (see docs/media/README.md for the sources),
scaled to a common width and saved as an animated WebP. The recordings themselves stay local
(measurements/ is not tracked); this script documents how the clips were made.

    python -m tools.video_analysis.make_readme_clips --ffmpeg <ffmpeg.exe>
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from runtime.paths import PROJECT_ROOT

M = PROJECT_ROOT/'measurements'
# name: (recording, start seconds, length seconds)
CLIPS = {
    'walk-the-stork': (M/'walk_the_stork_best_readme_20261214/walk_the_stork_original.mp4', 30, 8),
    'struggling': (M/'struggling_best_readme_20261215/struggling_original.mp4', 150, 8),
    'qwop-html': (M/'qwop_best_video_20261016/qwop_best_41p20s.mp4', 34, 8),
    'qwop-flash': (M/'qwop_flash_best_video_20261020/qwop_flash_best_fast_51_13s.mp4', 44, 8),
    'pikachu-volleyball': (M/'pikachu_best_readme_20261214/pikachu_original_silent.mp4', 20, 8),
    'clop': (M/'clop_video_20261101/ppo_web_speed2_best/clop_original.mp4', 14, 8),
    'dadnme': (M/'dadnme_v5_ladder_best_ten_20261103/dadnme_clear_original.mp4', 60, 8),
    'fancypants': (M/'fancypants_best_readme_20261214/s5/fancypants_original.mp4', 20, 8),
    'ramen': (M/'ramen_video_20261109/best_10001_s1/ramen_original.mp4', 30, 8),
    'mandu': (M/'mandu_video_20261109/best_10001_s1/mandu_original.mp4', 6, 8),
    'nunbit': (M/'nunbit_video_20261109/best_10001_s1/nunbit_original.mp4', 40, 8),
    'jukrim': (M/'jukrim_video_20261109/best_10002_s2/jukrim_original.mp4', 2, 8),
    'gogi': (M/'gogi_video_20261110/best_10001_s1/gogi_original.mp4', 60, 8),
    'lemonade': (M/'lemonade_video_20261110/best_10001_s1/lemonade_original.mp4', 40, 8),
}
WIDTH, HEIGHT, FPS = 320, 240, 12


def frames(ffmpeg, source, start, length):
    """Frames of [start, start+length) letterboxed into WIDTH x HEIGHT at FPS."""
    vf = (f'fps={FPS},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:flags=lanczos,'
          f'pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:black')
    raw = subprocess.run([str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-ss', str(start), '-t', str(length),
                          '-i', str(source), '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True, check=True).stdout
    data = np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    return [Image.fromarray(f) for f in data]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ffmpeg', default='ffmpeg')
    p.add_argument('--output', type=Path, default=PROJECT_ROOT/'docs/media')
    p.add_argument('--only', nargs='*')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for name, (source, start, length) in CLIPS.items():
        if a.only and name not in a.only:
            continue
        images = frames(a.ffmpeg, source, start, length)
        target = a.output/f'{name}.webp'
        images[0].save(target, save_all=True, append_images=images[1:], duration=round(1000/FPS), loop=0,
                       quality=60, method=6)
        print(f'{name}: {len(images)} frames, {target.stat().st_size/1024:.0f} KiB')


if __name__ == '__main__':
    main()
