# Human versus saved left policy

The human controls the right court; the exported left policy uses greedy argmax
at 25 physical frames/second. Both players use the original cached physics, with
the same observation ordering, affine scaling, action mapping, and power-key
edge semantics as the training/evaluation wrapper. A match ends at 15 points.
Switching away pauses play. No training process or CUDA inference is needed.

Prepare a standalone directory (from the repository root):

```powershell
& 'C:\Users\tkddu\miniconda3\envs\walk-the-stork\python.exe' -m tools.benchmark.play_pikachu --checkpoint 'PATH\TO\interrupted_left.pt' --output 'PATH\TO\NEW_PLAY_DIRECTORY'
& 'C:\Users\tkddu\miniconda3\envs\walk-the-stork\python.exe' -m http.server 8765 --bind 127.0.0.1 --directory 'PATH\TO\NEW_PLAY_DIRECTORY'
```

Open http://127.0.0.1:8765/. Arrow keys move/jump; Enter or Space triggers
power hit or a ground dive (with horizontal direction). P toggles pause;
Escape pauses. The serve selector resets a match, and subsequent points serve
from the scoring player's court. Human matches have no automatic rally timeout.

`sprite_sheet.json` and `sprite_sheet.png` are copied from
[gorisanson/pikachu-volleyball](https://github.com/gorisanson/pikachu-volleyball),
commit `6bc096ad9e25137ae27eb536a6eac1d056be7506`, under
`src/resources/assets/images/`. Physics and RNG modules are copied without
modification from the repository's already cached upstream modules.

`model.json` records the checkpoint path, iteration, parameter hash, file hash,
and fixed exported policy weights. The source checkpoint is never modified.
