# README clips

The animated WebP clips in this folder show the best checkpoint of each game (see [`checkpoints/`](../../checkpoints/README.md)) playing the
**original game**: the original SWF in Ruffle web 0.6.0 (headless Chrome, fixed virtual clock), the original QWOP web page, or the pinned
original Pikachu Volleyball web build. The model sees the same inputs as in the simulator, and each recording was checked against it
(engine/physics trace, observations or final score).

Each clip is an 8-second excerpt, letterboxed to 320×240 at 12 fps, without sound.
They are cut from the full recordings by [`tools/video_analysis/make_readme_clips.py`](../../tools/video_analysis/make_readme_clips.py);
the full recordings (with the original game's sound, except Pikachu Volleyball) stay in the untracked `measurements/` folder.

| Clip | Episode | Check | Recorder |
|---|---|---|---|
| `walk-the-stork.webp` | deterministic model-only run from the original start, 78,010 m | policy served live to the SWF; 0 faults, 0 replans | `tools/benchmark/record_ruffle_web.py stork` |
| `struggling.webp` | evaluation pattern replay, level cleared | 6,949 frames compared, max error 7.1e-14 | `tools/benchmark/record_ruffle_web.py struggling` |
| `qwop-html.webp` | seed 10001, 100 m in 41.20 s | original web page in Chrome | one-off script kept with the recording |
| `qwop-flash.webp` | seed 10001, 100 m in 51.13 s | original SWF in Ruffle | one-off script kept with the recording |
| `pikachu-volleyball.webp` | left: best model, right: website model v6; 15:8 | score and 14,884 physics frames match the comparison run; silent | pinned site snapshot, site renderer |
| `clop.webp` | original start, goal in 2,400 updates | 0 observation mismatches (`math=web`) | `tools/benchmark/record_clop_ruffle.py` |
| `dadnme.webp` | greedy, seed 10009, cleared | trace identical over 9,692 frames | `tools/benchmark/record_dadnme_ruffle.py` |
| `fancypants.webp` | sampled actions (torch seed 5), progress 3.28 (Bonus 4) | trace identical over 5,517 frames | `tools/benchmark/record_fancypants_ruffle.py` |
| `ramen.webp` … `lemonade.webp` | one evaluation episode of each Korean game | trace identical through the episode | `tools/benchmark/record_kflash_ruffle.py` |

The game art and sound in these clips belong to the original authors; the games themselves are not redistributed here
(see the main README's license section).
