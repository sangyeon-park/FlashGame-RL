# Best trained models

One model per game (and per QWOP version): the run with the best recorded result. Every other
checkpoint stays in the local `runs/` folders, which Git does not track. Each file is copied
unchanged from its run; [`manifest.json`](manifest.json) gives the source run, SHA-256, size and
saved training step.

| Game | File | Algorithm | Step | Best record |
|---|---|---|---:|---|
| `walk-the-stork` | [`walk-the-stork/best.pt`](walk-the-stork/best.pt) | PPO | 24,985,600 | 78,010 m before falling (one deterministic model-only episode from the original start) |
| `struggling` | [`struggling/best.pt`](struggling/best.pt) | PQN | 27,852,800 | clear rate 0.9375 (15/16 evaluation patterns) |
| `qwop` (`html`) | [`qwop/html/best.pt`](qwop/html/best.pt) | PPO | 29,900,800 | 100 m clean finish in 41.20 s game time (seed 10001); recorded in the original game |
| `qwop` (`flash`) | [`qwop/flash/best.pt`](qwop/flash/best.pt) | PPO | 25,804,800 | 100 m clean finish in 51.13 s game time (seed 10001), original Flash physics |
| `pikachu-volleyball` | [`pikachu-volleyball/best_left.pt`](pikachu-volleyball/best_left.pt), [`pikachu-volleyball/best_right.pt`](pikachu-volleyball/best_right.pt) | PPO (CUDA self-play, iteration 1280) | 5,368,709,120 | won 20/20 local matches against the website models (left v5 / right v6) and 10/10 official website matches |
| `clop` | [`clop/best.pt`](clop/best.pt) | PPO (math=web, speed-squared reward) | 29,491,200 | finishes the course in 2,400 frames (evaluation clear rate 1.0) |
| `dadnme` | [`dadnme/best.pt`](dadnme/best.pt) | PPO (combo_v5, horse enemy, prefix ladder) | 12,288,000 | greedy 8/10 clears (203-227 s) using 8 combo families |
| `fancypants` | [`fancypants/best.pt`](fancypants/best.pt) | PPO + RND (fancypants_cnn, route reward) | 32,768,000 | best in-training evaluation (route progress 3.21): reaches Bonus4, World 1 not cleared |
| `ramen` | [`ramen/best.pt`](ramen/best.pt) | PPO | 8,192,000 | wins, 15,000 won |
| `mandu` | [`mandu/best.pt`](mandu/best.pt) | PPO | 8,192,000 | success rate 1.0 |
| `nunbit` | [`nunbit/best.pt`](nunbit/best.pt) | PPO | 4,096,000 | success rate 1.0, mean 117,323 points |
| `jukrim` | [`jukrim/best.pt`](jukrim/best.pt) | PPO | 10,240,000 | survives 10.1 s on average (reference bot 7-9 s) |
| `gogi` | [`gogi/best.pt`](gogi/best.pt) | PPO (reward v4, warm start); sampled actions | 10,240,000 | clears 8/8 evaluation games with sampled actions, mean 52,798 points (argmax does not clear) |
| `lemonade` | [`lemonade/best.pt`](lemonade/best.pt) | PPO | 4,096,000 | reaches the end of the story in 8/8 games (14 points) |

The checkpoints are self-contained (learner settings, environment config and weights). Evaluate one with

```powershell
flashgame-rl evaluate checkpoints/qwop/html/best.pt --output evaluation.json
```

The game files themselves are not in Git: fetch or supply them first (see the main README).
`qwop/flash/best.pt` was saved under the former game ID `qwop-flash`; it loads as QWOP version `flash`.
Pikachu Volleyball keeps one network per court (`best_left.pt`, `best_right.pt`) from the same
self-play iteration. The Gogi policy clears only when actions are sampled.
