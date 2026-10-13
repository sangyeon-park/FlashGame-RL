"""Batched normal-mode Gogunbuntu MDP, derived from the bundled SWF.

Frame order input -> stage -> character -> rope was measured in Ruffle.
Full internal map queue is observed. Random pattern draws use a separate RNG;
they model the game's distribution, not Ruffle's PRNG bit sequence.
"""

from runtime.paths import PROJECT_ROOT, resource_path
import json
from pathlib import Path

import numpy as np
import torch

from games.struggling.simulator.score import CoinScore

DATA = json.loads(resource_path("RL/assets/struggling.json").read_text(encoding="utf-8-sig"))
MAPS = [DATA["map_patterns"][str(i)] for i in range(7)]
EASY = np.array(DATA["easy_pattern_percent_by_game_level"]) / 100.
LIMITS = np.array([50, 100, 150, 200, 250, 300, 1000])
ENDING = [2] * 10 + [4] + [2] * 6
QUEUE_SIZE = 27
OBSERVATION_DIM = 167
ACTION_DIM = 2
MODE_NAMES = ("run", "jump", "shoot", "rope", "spin")


class StrugglingSimulator:
    def __init__(self, num_envs, physics_dtype="float64", device="cpu", seed=None, fixed_pattern=None):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dtype = getattr(torch, physics_dtype)
        self.np_dtype = getattr(np, physics_dtype)
        self.rng = np.random.default_rng(torch.initial_seed() if seed is None else seed)
        self.coin_score = CoinScore(num_envs, torch.initial_seed() if seed is None else seed)
        self.fixed_pattern = fixed_pattern
        self.y = np.zeros(num_envs, dtype=self.np_dtype)
        self.dy = self.y.copy()
        self.tx, self.ty, self.rotation, self.speed = (self.y.copy() for _ in range(4))
        self.way, self.nextway, self.returns = (self.y.copy() for _ in range(3))
        self.mode, self.character, self.rope, self.pose = (np.zeros(num_envs, dtype=np.int64) for _ in range(4))
        self.level, self.count, self.frames, self.blocks = (self.mode.copy() for _ in range(4))
        self.button, self.click = (np.zeros(num_envs, dtype=bool) for _ in range(2))
        self.block_types = np.zeros((num_envs, 6), dtype=np.int64)
        self.block_x = np.zeros((num_envs, 6), dtype=self.np_dtype)
        self.queue = np.zeros((num_envs, QUEUE_SIZE), dtype=np.int64)
        self.queue_length = np.zeros(num_envs, dtype=np.int64)
        self.last_dead = np.zeros(num_envs, dtype=bool)
        self.last_success = np.zeros(num_envs, dtype=bool)
        self._reset(np.ones(self.num_envs, dtype=bool))

    def _reset(self, mask):
        self.coin_score.reset(mask)
        self.y[mask] = 365.
        self.speed[mask] = 15.
        for a in (self.dy, self.tx, self.ty, self.rotation, self.way, self.nextway,
                  self.returns, self.level, self.count, self.frames, self.blocks,
                  self.button, self.click, self.rope, self.pose, self.queue_length):
            a[mask] = 0
        self.mode[mask], self.character[mask] = 0, 1
        self.block_types[mask] = 2
        self.block_x[mask] = np.arange(6) * 150
        self.queue[mask] = 0

    def _run(self, mask):
        self.mode[mask], self.character[mask], self.rope[mask] = 0, 1, 0
        self.click[mask], self.pose[mask], self.rotation[mask] = False, 0, 0.

    def _spin(self, mask):
        self.mode[mask], self.character[mask], self.rope[mask] = 4, 3, 0
        self.pose[mask], self.dy[mask], self.rotation[mask] = 4, 45., 0.

    def _ground(self):
        return (((self.block_types == 2) | (self.block_types == 4)) &
            (self.block_x + 100 >= 198) & (self.block_x - 100 <= 202) &
            (self.y[:, None] + 2.05 >= 353.3) &
            (self.y[:, None] - 1.95 <= 403.3)).any(axis=1)

    def _fill_queue(self, ids):
        for idx in ids:
            if self.fixed_pattern is not None:
                pattern = self.fixed_pattern
            else:
                level = int(self.level[idx])
                easy = self.rng.random() < EASY[level]
                choices = MAPS[0 if easy else level + 1]
                pattern = choices[self.rng.integers(len(choices))]
            self.queue[idx] = 0
            self.queue[idx, :len(pattern)] = pattern
            self.queue_length[idx] = len(pattern)

    def advance(self, actions):
        action = actions.detach().cpu().numpy() if isinstance(actions, torch.Tensor) else np.asarray(actions)
        if action.shape != (self.num_envs,) or not np.isin(action, (0, 1)).all():
            raise ValueError("struggling actions must be a batch of button states 0/1")
        pressed = action.astype(bool)
        down, up = pressed & ~self.button, ~pressed & self.button
        self.button[:] = pressed
        self.click[down], self.click[up] = True, False
        jump = down & (self.mode == 0)
        shoot = down & (self.mode == 1)
        self.mode[jump], self.character[jump], self.pose[jump], self.dy[jump] = 1, 2, 1, 30.
        self.rotation[jump] = 0.
        self.mode[shoot], self.pose[shoot], self.rope[shoot], self.rotation[shoot] = 2, 2, 1, 0.
        self.tx[shoot], self.ty[shoot] = 212.5, self.y[shoot] - 54.4

        self.way += self.speed
        self.nextway += self.speed
        self.block_x -= self.speed[:, None]
        self.coin_score.scroll(self.speed)
        spawning = self.nextway >= 150
        ids = np.flatnonzero(spawning)
        fresh = ids[self.queue_length[ids] == 0]
        self._fill_queue(fresh)
        for idx in fresh:
            self.coin_score.queue_pattern(idx, self.queue[idx, :self.queue_length[idx]])
        new_types = self.queue[ids, 0].copy()
        self.queue[ids, :-1] = self.queue[ids, 1:]
        self.queue[ids, -1] = 0
        self.queue_length[ids] -= 1
        self.block_x[ids, :-1] = self.block_x[ids, 1:]
        self.block_types[ids, :-1] = self.block_types[ids, 1:]
        self.block_x[ids, -1] = 900 - self.nextway[ids]
        self.block_types[ids, -1] = new_types
        self.nextway[ids] -= 150
        self.count[ids] += 1
        self.blocks[ids] += 1
        success = np.zeros(self.num_envs, dtype=bool)
        success[ids] = new_types == 4
        levelup = spawning & (self.count >= LIMITS[self.level]) & ~success
        self.level[levelup] += 1
        self.count[levelup] = 0
        self.speed[levelup & (self.level < 3)] += 3
        self.speed[levelup & (self.level >= 3) & (self.level <= 5)] += 2
        for idx in np.flatnonzero(levelup & (self.level == 6)):
            length = self.queue_length[idx]
            self.queue[idx, length:length+len(ENDING)] = ENDING
            self.queue_length[idx] += len(ENDING)

        self.coin_score.spawn(ids, self.block_x[ids, -1])
        # Native stage callback collects coins before character/rope callbacks.
        self.coin_score.collect(self.y, self.pose, self.rotation, self.level)

        dead = (self.character == 1) & ~self._ground() & ~success
        ballistic = ((self.character == 2) | (self.character == 3)) & ~success
        gravity = np.where(self.character == 3, 5.25, 3.5)
        accelerating = ballistic & (self.dy > -20)
        self.dy[accelerating] -= gravity[accelerating]
        self.y[ballistic] -= self.dy[ballistic]
        falling = ballistic & (self.dy < 0)
        self.mode[falling & (self.mode != 2)] = 1
        landed = falling & (self.y >= 365) & self._ground()
        self.y[landed] = 365.
        self._run(landed)
        dead |= falling & (self.y > 470)

        # Snapshot: switching shooting -> attached must not run attached again this frame.
        rope_callback = self.rope.copy()
        shooting = (rope_callback == 1) & ~dead & ~success
        flying_tip = shooting & (self.ty > 0)
        missed = shooting & ~flying_tip
        self.rope[missed], self.mode[missed] = 0, 1
        self.tx[flying_tip] += 45
        self.ty[flying_tip] -= 35
        catch = flying_tip & ((self.block_types == 3) &
            (self.tx[:, None] >= self.block_x-110) & (self.tx[:, None] <= self.block_x+100) &
            (self.ty[:, None] >= 85) & (self.ty[:, None] <= 135)).any(axis=1)
        self.mode[catch], self.character[catch], self.rope[catch], self.pose[catch] = 3, 0, 2, 3
        self.dy[catch], self.rotation[catch] = 15., 45.
        adjust = catch & (self.ty < 125)
        self.tx[adjust] -= 125-self.ty[adjust]-5
        self.ty[catch] = 125.

        attached = (rope_callback == 2) & ~dead & ~success
        dead |= attached & (self.y > 550)
        attached &= ~dead
        self.tx[attached] -= self.speed[attached]
        theta = np.degrees(np.arctan2(self.ty-(self.y-55.95), self.tx-214.3)) + 70
        self.rotation[attached] = ((theta[attached]+180) % 360) - 180
        pull = attached & self.click & (self.dy > -30)
        release = attached & ~self.click & (self.dy < 30)
        self.dy[pull] -= 3.5
        self.dy[release] += 3.5
        self._spin(attached & self.click & (self.y < 175))
        self.y[attached] += self.dy[attached]
        self._spin(attached & (self.rotation < -70))
        self._spin(attached & (self.tx < 70))

        self.frames += 1
        self.last_dead[:], self.last_success[:] = dead, success
        return dead, success
