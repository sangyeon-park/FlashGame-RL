# README clips

The animated WebP clips in this folder show the best checkpoint of each game (see [`checkpoints/`](../../checkpoints/README.md)) playing the
**original game**: the original SWF in Ruffle web 0.6.0 (headless Chrome, fixed virtual clock), the original QWOP web page, or the pinned
original Pikachu Volleyball web build. The model sees the same inputs as in the simulator, and each recording was checked against it
(engine/physics trace, observations or final score).

Each clip is an 8-second excerpt, letterboxed to 320×240 at 12 fps, without sound.
They are cut from the full recordings by [`tools/video_analysis/make_readme_clips.py`](../../tools/video_analysis/make_readme_clips.py);
the full recordings stay in the untracked `measurements/` folder.

| Clip | Episode | Check | Recorder |
|---|---|---|---|
| `walk-the-stork.webp` | deterministic model-only run from the original start, 78,010 m | policy served live to the SWF; 0 faults, 0 replans | `tools/benchmark/record_ruffle_web.py stork` |
| `struggling.webp` | evaluation pattern replay, level cleared | 6,949 frames compared, max error 7.1e-14; on-screen score equal on every frame (58,835) | `tools/benchmark/record_ruffle_web.py struggling` |
| `qwop-html.webp` | seed 10001, 100 m in 41.20 s | original web page in Chrome | one-off script kept with the recording |
| `qwop-flash.webp` | seed 10001, 100 m in 51.13 s | original SWF in Ruffle | one-off script kept with the recording |
| `pikachu-volleyball.webp` | left: best model, right: website model v6; 15:8 | score and 14,884 physics frames match the comparison run; silent | pinned site snapshot, site renderer |
| `clop.webp` | original start, goal in 2,400 updates | 0 observation mismatches (`math=web`) | `tools/benchmark/record_clop_ruffle.py` |
| `dadnme.webp` | greedy, seed 10009, cleared | trace identical over 9,692 frames | `tools/benchmark/record_dadnme_ruffle.py` |
| `fancypants.webp` | sampled actions (torch seed 5), progress 3.28 (Bonus 4) | trace identical over 5,517 frames | `tools/benchmark/record_fancypants_ruffle.py` |
| `ramen.webp` … `lemonade.webp` | one evaluation episode of each Korean game | trace identical through the episode | `tools/benchmark/record_kflash_ruffle.py` |

## Full-episode videos

Each game README starts with one **whole episode** as an MP4 video with sound. The videos are hosted as GitHub attachments
(`github.com/user-attachments/...`), not in the repository. [`tools/video_analysis/make_readme_videos.py`](../../tools/video_analysis/make_readme_videos.py)
re-encodes the full recordings to fit the 10 MB attachment limit (H.264/AAC; the frame rate is halved only for Dad 'n Me,
the 11-minute Pikachu Volleyball match is split into two parts and the 38-minute Walk the Stork episode into eight).

| Game | Sound |
|---|---|
| Walk the Stork, Struggling, Dad 'n Me, Fancy Pants, 슈의 라면가게, 고향만두 만들기, 눈빛보내기, 죽림고수, 줌마의 고기굽기, 레모네이드 팔기 | output of the Ruffle web audio mixer on the same ideal clock as the video |
| QWOP (html) | the original page's WebAudio output, recorded with the screen |
| CLOP | rebuilt from the original SWF sound effects at the recorded game events |
| QWOP (flash) | rebuilt: the original ActionScript sound rules applied to the recorded episode, with the samples from the SWF |
| Pikachu Volleyball | rebuilt: the site's sound calls logged while replaying the same match, rendered from the site's sound files with its volume, stereo pan and compressor; background music off (site default) |

The game art and sound in these clips and videos belong to the original authors; the games themselves are not redistributed here
(see the main README's license section).
