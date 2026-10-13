# 130,000 m reachability experiment

## Conclusion

A model trajectory reaches **130,001 m at update 88,635**, retaining at least
**1.024401 degrees** to either fall boundary. A fresh scalar replay from
`b=0, bs=1, bi=1` validates every action. This run evaluates the gravity term
in the original source's order `(b / 3) * bi / 100`.

This is a computational witness in a floating-point model, not an observed
Ruffle score, not a guarantee under disturbances, and not a maximum-distance
proof. The existing playable SWF and launcher were not changed by this experiment.

## Methods

`experiment_viability.py` computes approximate backward finite-horizon survival
values over angle and velocity grids, using bilinear interpolation and difficulty
rounded to an integer and held fixed within the horizon. It switches from the
existing one-step controller at input scale 120. The 1-degree/80-update version
fails at 129,415 m. Grid interpolation is only a heuristic: neither a nonzero
value nor zero value proves true survival or impossibility.

`search_survival_path.py` follows the existing one-step feedback policy for
60,000 updates, then retains up to 512 distinct candidate states per update.
It branches over left/none/right, rejects boundary violations, and uses 2-degree
phase-space cells only to deduplicate candidates; actual states are never snapped
to a grid. Parent indices reconstruct a complete input sequence, which is replayed
with a scalar transition from the initial state before success is reported.

The reported path is chosen with knowledge of the full search to the target.
It is not a real-time feedback policy and must not be advertised as one.

## Recorded results

| Method | Arithmetic | Result | Minimum margin |
|---|---|---:|---:|
| Backward grid 1 degree, horizon 80 | Previous Python model | Fell at 129,415 m | Boundary crossed |
| Backward grid 0.5 degree, horizon 80 | Previous Python model | Fell at 124,620 m | Boundary crossed |
| Forward path, width 512 | Previous Python model | Alive at 130,001 m | 0.0373 degrees |
| Forward path, 1-degree constraint | Previous Python model | Alive at 130,001 m | 1.0019 degrees |
| Forward path, 5-degree constraint | Previous Python model | Search exhausted at 128,378 m | 5.0013 degrees on last retained path |
| Forward path, 1-degree constraint | SWF expression order | Alive at 130,001 m | 1.0244 degrees |

Search exhaustion under a safety constraint is not a physical impossibility
proof; pruning may discard useful paths. Success is a lower bound, not a maximum.
The finer grid did not improve the feedback run. Interpolation, frozen difficulty
and a finite horizon still change decisions; this is not a converged exact
backward-reachability computation.

## Numerical sensitivity

Replaying the previous-model witness with the equivalent gravity expression in
SWF evaluation order, without feedback, causes a boundary violation by update 599.
Small floating-point differences grow in this unstable system. Re-searching with
the SWF evaluation order nevertheless finds a separate successful witness. Flash
display-transform rounding and actual runtime differences remain unvalidated.
The next runtime implementation must read state and replan, not blindly replay
88,635 saved actions.

## Reproduce

```bat
conda run --no-capture-output -n walk-the-stork python experiment_viability.py
conda run --no-capture-output -n walk-the-stork python search_survival_path.py --margin 1 --arithmetic swf
```

Reports and action arrays are saved under `measurements/viability/`. The
SWF-order witness is `path_width512_target130000_margin1.0_swf_actions.npy`;
its adjacent JSON contains the replay result and configuration. Frame count
divided by 30 is only nominal game time, not a measured wall-clock duration.
