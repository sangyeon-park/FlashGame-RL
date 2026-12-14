# FlashGame-RL

A Gymnasium-compatible benchmark for learning state-based game policies, with native batched simulators and a common training/evaluation interface.

## Best models

Each clip is the best checkpoint of that game playing the **original game** (original SWF in Ruffle, or the original web build), driven by the same actions as in the simulator. Click a clip for the full recorded episode with sound, how the game works, its goal and the MDP.

<table>
  <tr>
    <td align="center" width="25%"><a href="envs/walk_the_stork/README.md"><img src="docs/media/walk-the-stork.webp" width="200" alt="Walk the Stork"><br><b>Walk the Stork</b></a><br><sub>78,010 m (PPO)</sub></td>
    <td align="center" width="25%"><a href="envs/struggling/README.md"><img src="docs/media/struggling.webp" width="200" alt="Struggling"><br><b>Struggling</b></a><br><sub>clear rate 0.94 (PQN)</sub></td>
    <td align="center" width="25%"><a href="envs/qwop/README.md"><img src="docs/media/qwop-html.webp" width="200" alt="QWOP (html)"><br><b>QWOP (html)</b></a><br><sub>100 m in 41.20 s</sub></td>
    <td align="center" width="25%"><a href="envs/qwop/README.md"><img src="docs/media/qwop-flash.webp" width="200" alt="QWOP (flash)"><br><b>QWOP (flash)</b></a><br><sub>100 m in 51.13 s</sub></td>
  </tr>
  <tr>
    <td align="center" width="25%"><a href="envs/pikachu_volleyball/README.md"><img src="docs/media/pikachu-volleyball.webp" width="200" alt="Pikachu Volleyball"><br><b>Pikachu Volleyball</b></a><br><sub>20/20 vs site models</sub></td>
    <td align="center" width="25%"><a href="envs/clop/README.md"><img src="docs/media/clop.webp" width="200" alt="CLOP"><br><b>CLOP</b></a><br><sub>finish in 40 s</sub></td>
    <td align="center" width="25%"><a href="envs/dadnme/README.md"><img src="docs/media/dadnme.webp" width="200" alt="Dad 'n Me"><br><b>Dad 'n Me</b></a><br><sub>8/10 clears, 8 combo families</sub></td>
    <td align="center" width="25%"><a href="envs/fancypants/README.md"><img src="docs/media/fancypants.webp" width="200" alt="Fancy Pants"><br><b>Fancy Pants</b></a><br><sub>reaches Bonus 4 (not cleared)</sub></td>
  </tr>
  <tr>
    <td align="center" width="25%"><a href="envs/ramen/README.md"><img src="docs/media/ramen.webp" width="200" alt="슈의 라면가게"><br><b>슈의 라면가게</b></a><br><sub>win, 15,000원</sub></td>
    <td align="center" width="25%"><a href="envs/mandu/README.md"><img src="docs/media/mandu.webp" width="200" alt="고향만두 만들기"><br><b>고향만두 만들기</b></a><br><sub>success 1.0</sub></td>
    <td align="center" width="25%"><a href="envs/nunbit/README.md"><img src="docs/media/nunbit.webp" width="200" alt="눈빛보내기"><br><b>눈빛보내기</b></a><br><sub>117,323 points</sub></td>
    <td align="center" width="25%"><a href="envs/jukrim/README.md"><img src="docs/media/jukrim.webp" width="200" alt="죽림고수"><br><b>죽림고수</b></a><br><sub>10.1 s survival</sub></td>
  </tr>
  <tr>
    <td align="center" width="25%"><a href="envs/gogi/README.md"><img src="docs/media/gogi.webp" width="200" alt="줌마의 고기굽기"><br><b>줌마의 고기굽기</b></a><br><sub>8/8 clears (sampled)</sub></td>
    <td align="center" width="25%"><a href="envs/lemonade/README.md"><img src="docs/media/lemonade.webp" width="200" alt="레모네이드 팔기"><br><b>레모네이드 팔기</b></a><br><sub>story finished, 14/14</sub></td>
  </tr>
</table>

These clips are 8-second silent excerpts; each game's README shows one whole episode as a video with sound. Sources: [docs/media/README.md](docs/media/README.md). All environments: [envs/README.md](envs/README.md).

## Games

| Game ID | Version | Game source | Observation | Actions |
|---|---|---|---:|---:|
| `walk-the-stork` | | Flash SWF-derived physics | 3 | 3 |
| `struggling` | | Flash SWF-derived normal mode | 167 | 2 |
| `qwop` | `html` (default) | Original HTML5 JavaScript / Box2D in Chrome | 253 | 16 |
| `qwop` | `flash` | Original Flash SWF ActionScript Box2D in Ruffle, or its extracted physics run directly in Node | 253 | 16 |
| `pikachu-volleyball` | | Pinned original web JavaScript physics in Node.js | 36 | 18 |
| `clop` | | Original-source Nape on CPU (Node or bit-identical native C++); experimental complete CUDA physics | 358 | 16 |
| `dadnme` | | Original Dad 'n Me AVM1 bytecode on a headless engine (Node, native C++ or CUDA; frame-exact vs Ruffle web) | 256 | 36 |
| `fancypants` | | Original Fancy Pants World 1 AVM1 bytecode on the headless engine (frame-exact vs Ruffle web) | 1127 | 18 |
| `ramen` | | Original 슈의 라면가게 (Shu's Ramen Shop) AVM1 bytecode on the headless engine (frame-exact vs Ruffle web) | 86 | 14 |
| `mandu` | | Original 고향만두 만들기 (Gohyang Mandu) AVM1 bytecode on the headless engine (frame-exact vs Ruffle web) | 59 | 17 |
| `nunbit` | | Original 눈빛보내기 (Nunbit) AVM1 bytecode on the headless engine (frame-exact vs Ruffle web) | 96 | 12 |
| `jukrim` | | Original 죽림고수 (Jukrim Gosu) AVM1 bytecode on the headless engine (frame-exact vs Ruffle web) | 80 | 9 |
| `gogi` | | Original 줌마의 고기굽기 (Gogi) AVM1 bytecode on the headless engine (frame-exact vs Ruffle web) | 169 | 21 |
| `lemonade` | | Original 레모네이드 팔기 (Lemonade) AVM1 bytecode on the headless engine (frame-exact vs Ruffle web) | 23 | 2 |

A game with several versions keeps one game ID: choose the version with `--version` on the command line (`flashgame-rl train --game qwop --version flash ...`), `version=` in `make`/`make_vector`/`make_tensor_env`/`resolve_config`, or `gym.make("FlashGameRL/QWOP-v0", version="flash")`. The default version keeps the plain ID; another version is stored as `<game>/<version>` (for example `qwop/flash`) in configs, checkpoints and the default run folder `runs/qwop/flash/`. Checkpoints saved under the former ID `qwop-flash` still load. The best trained model of each game is kept in [`checkpoints/`](checkpoints/README.md).

Training runs use the simulators. A simulator evaluation is distinct from Ruffle playback, state injection or a recorded real-game attempt. Compact QWOP observations are not claimed to contain every hidden solver variable.

## Install

Python 3.10+ is required. From this checkout:

```powershell
python -m pip install -e .
python -m pip install -e ".[qwop]"
flashgame-rl fetch-qwop
flashgame-rl fetch-pikachu
# Windows: requires Node.js, local FFDec/JRE and the clop extra; also builds the default native worker:
flashgame-rl fetch-clop
```

QWOP uses an installed Chrome by default. The QWOP extra provides Playwright, websocket-client and the optional embedded backend. Original downloaded QWOP assets are verified by SHA-256 and are not redistributed in the wheel. The Walk the Stork and Struggling simulators are Python re-implementations and need no game movie; original SWF files and Pikachu sprite art are not redistributed (see docs/SOURCES.md). Optional extras are `kron`, `engine` and `plots`.

The existing local Conda environment remains `walk-the-stork`; the project and distribution name is FlashGame-RL. Activating that environment exposes `flashgame-rl`. `python -m flashgame_rl` provides the same commands.

## Use Gymnasium

```python
import gymnasium as gym
import flashgame_rl

env = gym.make("FlashGameRL/WalkTheStork-v0")
try:
    observation, info = env.reset(seed=1)
    observation, reward, terminated, truncated, info = env.step(1)
finally:
    env.close()
```

`flashgame_rl.make("struggling")` and `flashgame_rl.make("qwop")` create the other scalar environments. Scalar environments require reset after an episode ends.

## Use native batching

```python
import numpy as np
import torch
import flashgame_rl

vec = flashgame_rl.make_vector("struggling", num_envs=128)
try:
    observations, infos = vec.reset(seed=1)
    observations, rewards, terminated, truncated, infos = vec.step(
        np.zeros(128, dtype=np.int64)
    )
finally:
    vec.close()

batch = flashgame_rl.make_tensor_env("walk-the-stork", num_envs=128, device="cpu")
try:
    observations = batch.reset(seed=1)
    outcome = batch.step(torch.ones(128, dtype=torch.long))
finally:
    batch.close()
```

The NumPy vector API follows Gymnasium and uses the native batch simulator rather than 128 scalar Python environments. The Torch API returns `StepBatch` directly and retains device tensors. Both batch APIs use same-step autoreset. Terminal observations are preserved separately; see [API and episode-boundary contracts](docs/API.md).

## Train and evaluate

```powershell
flashgame-rl list
flashgame-rl train --game walk-the-stork --algorithm pqn --model mlp --total-timesteps 24000000 --seed 1
flashgame-rl train --game struggling --algorithm ppo --total-timesteps 24000000 --seed 1
flashgame-rl train --game qwop --algorithm pqn --total-timesteps 24000000 --seed 1
flashgame-rl evaluate runs/walk-the-stork/<run>/final.pt --output evaluation.json
python -m tensorboard.main --logdir runs --port 6006
```

`python -m training.train` and `python -m training.evaluate` are also supported. Algorithm-specific options are available with `flashgame-rl train --algorithm <name> --game <game> --help`.

| Algorithm | walk-the-stork | struggling | qwop | Model |
|---|---|---|---|---|
| `pqn` | yes | yes | yes | MLP Q network |
| `ppo` | yes | yes | yes | MLP actor/value heads |
| `sac` | no | no | finite tasks | categorical MLP actor/Q networks |
| `flashsac_discrete` | no | no | yes | original Flash layers, discrete adaptation |
| `fasttd3_keys` | no | no | yes | pinned TD3 network, latent signs -> native keys |

FlashSAC-discrete and FastTD3-keys retain their existing QWOP adaptations; these are not reproductions of the papers' continuous-control benchmarks. Replay algorithms use repeat1 and the selected QWOP observations (253 by default). Their existing bounded replay/model limits remain enforced. Legacy checkpoints retain their saved 288-dimensional inputs during evaluation/resume.

Pikachu Volleyball additionally supports PPO through the registered-game runner.
It mirrors right-court observations and policy actions into a canonical left-court
frame, with fixed observation normalization, 35 self/opponent/ball features plus an
actual left (-1) / right (+1) side feature, and the existing ReLU model. The physics
engine keeps its original world coordinates and asymmetry. Training and evaluation
default to original starting positions (`initial_jitter=false`). A shared policy
learns both sides against frozen historical opponents mixed with the original AI.
Node.js is required. Run `python -m games.pikachu_volleyball.prepare` for a
preflight without learning. See [Pikachu setup, training command and evaluation](docs/mdp/pikachu_volleyball.md)
for the 128-wide baseline, four side/serve evaluation cells and current no-resume
limitation. Evaluation uses pinned DuckLL 8.0 presets L0-L10 plus L10+serve and
L8+serve: one full 15-point match per court and setting (26 total) for periodic
evaluation. The protected trial audits best/final separately with 20 matches per
setting (260 total). Best models are selected by the mean of the 13 match win rates.
DuckLL is not added to the training opponent pool. Live website comparison
still requires a separate inference bridge.

Pikachu also has an optional CUDA simulation backend for current self-play,
random/builtin opponents and frozen-policy leagues. Physics, autoreset and rollout
data stay on GPU. The default evaluation API audits against original JS/DuckLL;
the specialized mastery and dual-court pipelines use the separately validated CUDA
DuckLL evaluator. Select the CUDA environment
preset explicitly; see [GPU setup, limits and measured performance](docs/GPU_SIMULATION.md).

Recorded [court-separated policy comparisons](docs/comparisons/pikachu_threeway_courts_20261026.md)
distinguish self-play, DuckLL-trained checkpoints and the website's left v5/right v6.

PQN retains LayerNorm by default. PPO enables it only with `--layer-norm`. Existing rollout defaults, optimizer learning rates, initialization and legacy reward presets are preserved. Kron never silently changes the selected learning rate. QWOP's current default task is `run` (HumanoidBench-style height × upright × control × forward speed, H=1.3m and V=100/45.530m/s); alternative task presets include `completion_distance`, `completion_time`, `bounded_progress`, `completion_priority`, `landing_dense` and `progress`, subject to their existing valid combinations. Completion-time potential shaping requires gamma=1.

Models and resolved settings are printed before learning. TensorBoard records training/evaluation metrics and on-policy weight norm, effective rank, dormant neurons and activation entropy. Plasticity samples up to 256 observations from the latest rollout, using independent RNG and restoring hooks/modes.

All five trainers print progress percentage, steps, elapsed time, estimated time
remaining, latest evaluation and best model to the console every 10 seconds
(at a training/report boundary). Evaluation results and new best checkpoints print
immediately. Interactive terminals refresh one status panel in place; redirected
stdout keeps chronological status records without terminal escape sequences.
Use `--progress-interval 5` to change the interval or `--no-progress` to disable
these reports. QWOP reports return, distance, reward per frame, clean completion
and termination reason separately. `status.json` retains both `latest_eval` and
`best_eval`; console verbosity does not change model/optimizer settings.
See [direct training commands and discount-factor references](docs/TRAINING.md).

## Results and resume

Default outputs are `runs/<game>/<algorithm>_<timestamp>/`. Each run includes config, resolved settings, source/asset provenance, startup report, TensorBoard, checkpoints and evaluations. `--output` accepts a custom path.

PPO/PQN finish and close the random-policy baseline environments before creating
the persistent training batch. Periodic evaluations create temporary environments
and close them after evaluation; the training episodes remain intact.

QWOP `run` selects `best.pt` by the highest finite mean evaluation episode return, keeping the incumbent on ties. Distance, clean completion rate/time and mean reward per physical frame are reported separately. Legacy tasks retain their clean-landing/time criterion. See the [reward definition and examples](docs/mdp/qwop.md) and [run reward validation](docs/validation/qwop_run.md).

```powershell
flashgame-rl train --resume runs/walk-the-stork/<run>/interrupted.pt --total-timesteps 24000000
```

PQN/PPO resume uses saved settings and keeps the same run directory. Incompatible explicit settings are rejected. Checkpoints without saved environment/RNG state restart the current episodes. Older separate PPO models retain evaluation-only compatibility. Replay-algorithm resume is not supported.

## Project layout

- `games/`: asset provenance (original game files are fetched or supplied locally), simulator physics and lightweight game runtimes.
- `envs/`: observation/action/reward/task definitions and Gymnasium/tensor adapters.
- `models/`: neural networks and feature/policy/value/Q heads.
- `algorithms/`: rollout/replay, return targets, losses and update equations.
- `training/`: CLI, trainers, evaluation, metrics, optimizer, logging and checkpoint persistence.
- `runtime/`, `experiments/`, `tools/`: process ownership, protected studies, source snapshots and diagnostics.
- `configs/`, `runs/`, `tests/`, `docs/`: presets, per-game runs, validation and user documentation.
- `models/_vendor/`, `tests/reference/`, `algorithms/licenses/`: minimal pinned runtime/test sources and upstream licenses; see [source attribution](docs/SOURCES.md).
- `archive/` and `third_party/`: local research history and full reference checkouts, excluded from Git and distribution.

Existing research data remains in measurements. Legacy run paths are maintained through a directory junction. Old RL commands are retired. Read the [migration and checkpoint notes](docs/MIGRATION.md) and [API/extension guide](docs/API.md). Historical archive files are available only in local checkouts that retained them.

Git tracks source, documentation, tests, small validation summaries, asset provenance and the best model of each game in [`checkpoints/`](checkpoints/README.md). Other runs and checkpoints, TensorBoard events, measurements, generated verification packages/backups and archived local emulator binaries are excluded. Download QWOP assets with `flashgame-rl fetch-qwop` after cloning.

## Validation

```powershell
python tools/run_flashgame_tests.py
python tools/smoke_flashgame_rl.py
```

The migration captures fixed original-start action traces, compares simulator outputs and five initial model states, and checks scalar/vector ownership, seed and episode semantics. Public CLI smoke tests train, save and evaluate all nine supported game/algorithm pairs. These are finite checks, not a proof of global runtime equivalence or infinite survival.

`python tools/verify_migration_baseline.py` additionally compares against the local migration fixtures in `docs/migration/baseline/`. Those recorded arrays/checkpoints are excluded from Git; the comparison summaries remain in the documentation.

## MDPs and extensions

Detailed Korean MDP guides explain the actual states, observation indices, actions, rewards, frame order and executable sample data for [Walk the Stork](docs/mdp/walk-the-stork.md), [Struggling](docs/mdp/struggling.md) and [QWOP](docs/mdp/qwop.md).

Use the abstract [game, model and algorithm extension contracts](docs/EXTENDING.md) and register factories instead of editing central switches. The [runnable tutorial](examples/extending.py) registers a fourth toy game, a residual Q model and a small algorithm. Load it with `--plugin examples.extending` from this checkout. Existing benchmark games keep their physics, rewards and specialized training runners.

## Edit state or reward

Start with [envs/README.md](envs/README.md) and the game's own `envs/<game>/README.md`. Each game keeps `env.py`, `state.py` and `reward.py` together under `envs/<game>/`. Observation spaces and PPO/PQN input dimensions follow the state definition. QWOP's native JS reward and export helpers live in its game folder; policy input projection happens after reward calculation.

## License and game rights

The code in this repository is released under the [MIT License](LICENSE). Bundled or adapted third-party code keeps its own license; see [source attribution](docs/SOURCES.md) and `algorithms/licenses/`.

The games themselves (QWOP, CLOP, Walk the Stork, Struggling, Pikachu Volleyball, Dad 'n Me, Fancy Pants Adventures, 슈의 라면가게, 고향만두 만들기, 눈빛보내기, 죽림고수, 줌마의 고기굽기 and 레모네이드 팔기) belong to their respective authors and publishers. This project is an unaffiliated research benchmark: it does not redistribute original game movies, scripts or art. Assets are downloaded from their public sources by the `fetch-*` commands or must be supplied locally, and the MIT License does not apply to them. The only original game imagery in the repository is the short silent gameplay clips in [`docs/media/`](docs/media/README.md), recorded from the trained models playing each game. The full-episode videos with sound shown in the game READMEs are hosted as GitHub attachments, not in the repository. The MIT License applies to neither.
