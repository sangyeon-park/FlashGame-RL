# Upstream sources retained by FlashGame-RL

Complete upstream checkouts in `third_party/` and historical research in
`archive/` are local-only, ignored by Git and excluded from distribution.
The following minimal files remain necessary for supported runtime and tests.

Pikachu Volleyball uses two unmodified JavaScript modules from
[`gorisanson/pikachu-volleyball`](https://github.com/gorisanson/pikachu-volleyball),
commit `6bc096ad9e25137ae27eb536a6eac1d056be7506`.
URLs and SHA-256 values are in `games/pikachu_volleyball/assets/provenance.json`.
The original modules are local downloads under ignored `assets/upstream/`;
they are not redistributed in this project's Git tree or wheel. Our Node
wrapper uses the upstream custom RNG interface and does not edit those modules.

The optional `games/pikachu_volleyball/physics.cu` backend is a CUDA port of that
pinned physics and builtin AI. It follows the integer transition/frame order and
is tested against the unmodified JS, including hidden solver-free game state and
RNG state. It omits sound/rendering and post-rally victory animation. CUDA reset
and opponent-selection RNG scheduling differs from the Node wrapper; finite
transition parity is not a claim of identical top-level-seed training traces.

`duckll_generated.cuh` is generated from the pinned DuckLL physics source;
its source commit/hash are in the header and `tools/benchmark/generate_duckll_cuda.py`.
The small browser player uses `sprite_sheet.json` (frame coordinates, retained in
Git) and `sprite_sheet.png` from the pinned gorisanson commit under
`games/pikachu_volleyball/human_play/`. The image is original game art, so it is
not redistributed: `flashgame-rl fetch-pikachu` downloads it and checks the
SHA-256 recorded under `display_assets` in the provenance manifest.

The Walk the Stork and Struggling simulators are Python re-implementations and
need no game movie at run time. Their original SWF files are not redistributed
either; `provenance.json` in each asset folder records the SHA-256 of the movie
the simulator was derived from. Tools that replay inside the real game
(`tools/benchmark/play_game.py`, `tools/video_analysis/swf_headers.py`) expect a
locally supplied copy at `games/walk_the_stork/assets/bird.swf` and
`games/struggling/assets/struggling.swf`. No decompiled game script is kept in
Git: `play_game.py` exports the two clip scripts it needs from the local SWF
with JPEXS FFDec (`FFDEC_HOME`, or `.proof-deps/ffdec`) and patches them in a
temporary folder.

Evaluation also downloads DuckLL's `physics.js`, `rand.js` and UI preset source
at commit `21e32c13becec2a55fe24082d8720667b894cd76` (engine 8.0), recorded in
`games/pikachu_volleyball/assets/duckll_provenance.json`. Original files live
under ignored `assets/duckll_upstream/`. A DOM-free UI shim exposes the exact
L0-L10 settings plus the requested L10+serve and L8+serve variants. The physics
and RNG source bytes are not edited. Both the physics and separate AI random
streams are seeded by the evaluation wrapper; the resulting draws are not
claimed to match the video's unknown random seeds.

| Source | Retained location | Purpose |
|---|---|---|
| FastTD3 `fast_td3.py` | `models/_vendor/fast_td3.py` | Pinned Actor/Critic implementations used by FastTD3-keys |
| CleanRL PPO/SAC scripts | `tests/reference/` | Independent update/default parity tests; excluded from the wheel |
| FastTD3, FlashSAC, CleanRL licenses | `algorithms/licenses/` | Notices for copied/adapted code, included in the wheel |

FastTD3 source is byte-identical to the retained original at
`younggyoseo/FastTD3`, commit `229ed59bbf43ea2f7a2d5d90d1076314839944d7`.
Its SHA-256 is `795262977bd7dfe20a1950874cbe6ae45e59ef8cad7419eaaaf666905bc018c4`.
`models/flash_layers.py` retains FlashSAC layers adapted from
`Holiday-Robot/FlashSAC`, commit `87edc9061150ae9e962dd84e6544e27a1554b3ab`.
The original provenance manifests under `algorithms/licenses/` describe the full
upstream snapshots, including files not distributed here.

CleanRL commits and source URLs are recorded in
`tests/reference/CLEANRL_SOURCE.md` and `cleanrl_sac_atari_source.json`.
PPO/PQN reference repository/commit metadata also remain in `configs/schema.py`.

Removing these directories from the current Git tree preserves local files and
existing Git history. It does not rewrite old commits or shrink their historical
objects.

## README gameplay clips

`docs/media/*.webp` are 8-second silent excerpts of the best checkpoints playing the original games
(see [`docs/media/README.md`](media/README.md)). They show the original game art; the games, their art and
sound remain the property of their authors and are not covered by this repository's MIT License. The full-episode videos
linked from the game READMEs are GitHub attachments outside the repository and are covered the same way.
