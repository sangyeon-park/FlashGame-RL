# Upstream sources retained by FlashGame-RL

Complete upstream checkouts in `third_party/` and historical research in
`archive/` are local-only, ignored by Git and excluded from distribution.
The following minimal files remain necessary for supported runtime and tests.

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
