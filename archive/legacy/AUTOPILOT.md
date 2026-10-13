# Internal-model autopilot

`emulator/bird_autopilot.swf` preserves the original game's fall limits and
physics, but computes its left/no-input/right decision inside the SWF's own
`enterFrame` handler. This removes the OS keyboard and screenshot delay.

Run `run_internal_autopilot.bat`, then press Space twice. The first press
prepares the stork and the second begins the walk.

The controller uses the extracted state variables directly:

- `body._rotation` - lean angle `b`
- `bs` - angular velocity
- `bi` - input strength, increased by `0.002` every physics update

For every update it evaluates `u = -1, 0, +1` with the original transition:

```text
bi' = bi + 0.002
bs' = bs + bi' * (u + b / 300)
b'  = b + bs'
```

It picks the action whose next `b'` is closest to -15 degrees, the midpoint of
the asymmetric fall range [-110, 80] degrees. The 30 Hz gate matches the SWF header's
declared frame rate on the bundled Ruffle build.

The standalone model is in `survival_model.py`; policies are in
`survival_policy.py`; and `test_survival_model.py` checks transition order,
fall timing, and long-horizon viability.

## Measured result

`measurements/autopilot_clean_checkpoints/240s.png` shows the stork still
alive at 240 seconds and 1001 m. This exceeds the previous external-keyboard
best of 175.84 seconds by 64.16 seconds. The experiment intentionally stopped
at 240 seconds, so 1001 m is a verified lower bound, not the maximum.

## Logging update

The launcher now opens `emulator/bird_autopilot_logged.swf` through
`launch_logged_autopilot.py`. Keep the launcher console open during play.
Each run gets a new `measurements/runs/<timestamp>/` directory containing:

- `states.csv`: every physics update, before/after angles and velocities,
  outer clip rotation, input scale, chosen action, frame, wall time, distance,
  alive status (`going`) and fall direction (`19` right, `23` left).
- `ruffle.log`: raw engine and ActionScript trace output.
- `run.json`: SWF path and SHA256 for identifying the exact tested binary.

Rows are flushed as they arrive, including the terminal update. After the
fall animation changes the display tree, `angle_after` may be `undefined`;
the decisive `angle_before`, velocity and fall direction remain recorded.
Closing the game manually is an interruption, not a recorded fall.
The original `bird_autopilot.swf` is retained, but launching it directly does
not enable this CSV capture. The policy remains one-step so the next fall can
be compared with the previous run. Stop the game by closing its window.

Logging was verified in the real runtime for normal play and in a separate
diagnostic SWF initialized beyond the fall boundary. The diagnostic is not
the playable logged SWF. Sources are checked in under `autopilot_scripts`;
rebuild with `build_logged_autopilot.py --java <java.exe> --ffdec <ffdec.jar>`.

## Horizon experiment (model only)

Reproduce with `python benchmark_survival.py`. Results are saved to
`measurements/horizon_comparison.csv`. All start at b=0, velocity=1, bi=1.

| Policy | Distance at termination | Nominal seconds (frames/30) |
|---|---:|---:|
| 1-step center | 94,857 m | 2,521.3 |
| 2-step exhaustive | 115,360 m | 2,782.2 |
| 3-step exhaustive | 118,299 m | 2,817.6 |
| 5-step beam, width 24 | 125,874 m | 2,907.0 |
| 8-step beam, width 24 | 125,708 m | 2,905.0 |

Multi-step policies maximize minimum predicted angular margin, then use
terminal center error and velocity as tie-breakers. Thus this compares
controller designs as well as horizons, not a controlled horizon-only study.
Beam search prunes paths; these results do not prove an optimal survival
limit. They do not predict an exact real-game score: the user's one-step
runtime result was 84,055 m rather than the model's 94,857 m. The >=33ms gate
can skip game ticks, so frames/30 is not measured wall time or guaranteed FPS.
The earlier claim that the gate exactly preserves 30 Hz was too strong.
