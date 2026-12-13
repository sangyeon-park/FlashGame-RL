"""Original AVM1 program executed by the shared C++ host/CUDA engine."""
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from games.dadnme.runtime import ROOT, OBSERVATION_DIM, STATS, ACTIONS

NATIVE = ROOT/'native'


def prepare():
    """Rebuild generated assets whenever one of their owning sources changes."""
    node = os.environ.get('FLASHGAME_NODE') or shutil.which('node')
    if not node:
        raise RuntimeError('Set FLASHGAME_NODE to Node.js')
    image = ROOT/'assets/native/program_env.bin'
    sources = list(ROOT.glob('*.cjs')) + list(NATIVE.glob('*.cjs'))
    if not image.exists() or max(p.stat().st_mtime for p in sources) > image.stat().st_mtime:
        subprocess.run([node, str(NATIVE/'build_program.cjs'), 'env'], check=True, capture_output=True)
    library = NATIVE/('dadnme_native.dll' if os.name == 'nt' else 'dadnme_native.so')
    sources = list(NATIVE.glob('*.h')) + [NATIVE/'host.cpp']
    if not library.exists() or max(p.stat().st_mtime for p in sources) > library.stat().st_mtime:
        compiler = shutil.which('g++')
        fallback = ROOT.parents[1]/'.proof-deps/clop-native/w64devkit/w64devkit/bin/g++.exe'
        if not compiler and fallback.exists():
            compiler = str(fallback)
        if not compiler:
            raise RuntimeError('g++ is required to build Dad n Me native backend')
        env = dict(os.environ, PATH=str(Path(compiler).parent)+os.pathsep+os.environ['PATH'])
        subprocess.run([compiler, '-O2', '-std=c++17', '-ffp-contract=off', '-fno-fast-math',
                        '-shared', '-static-libgcc', '-static-libstdc++', '-o', str(library), str(NATIVE/'host.cpp')],
                       env=env, check=True, capture_output=True)
    return image, library


@lru_cache(maxsize=1)
def library():
    image, path = prepare()
    dll = C.CDLL(str(path))
    fp = C.POINTER(C.c_float)
    for name, args, result in [
        ('dad_create', [C.c_void_p], C.c_void_p), ('dad_destroy', [C.c_void_p], None),
        ('dad_reset', [C.c_void_p, C.c_uint32, C.c_int, C.c_int, fp], C.c_int),
        ('dad_step', [C.c_void_p, C.c_int, C.c_int, fp, fp], C.c_int),
        ('dad_combo_config', [C.c_void_p, C.c_double, C.c_double], None),
        ('dad_combo_v3_config', [C.c_void_p, C.c_double, C.c_double], None),
        ('dad_combo_v4_config', [C.c_void_p, C.c_double, C.c_double, C.c_int32, C.c_double, C.c_double], None),
        ('dad_combo_v5_config', [C.c_void_p, C.c_double, C.c_int32, C.c_double, C.c_double, C.c_double, C.c_double, C.c_double, C.c_double, C.c_double, C.c_int32, C.c_int32], None),
        ('dad_horse_config', [C.c_void_p, C.c_int], None),
        ('dad_combo_stats', [C.c_void_p, fp], None),
        ('dad_tick', [C.c_void_p], C.c_int), ('dad_error_detail', [C.c_void_p], C.c_int),
        ('dad_bytes', [], C.c_uint64),
        ('dad_usage', [C.c_void_p, C.c_void_p], None),
    ]:
        fn = getattr(dll, name); fn.argtypes = args; fn.restype = result
    return dll, np.fromfile(image, dtype=np.int32)


def fp(a):
    return a.ctypes.data_as(C.POINTER(C.c_float))


def next_seed(base, index, episode):
    h = (((base ^ 0x9e3779b9)*0x85ebca6b) ^ ((index+1)*0xc2b2ae35) ^ (episode*0x27d4eb2f)) & 0xffffffff
    h ^= h >> 16; h = (h*0x7feb352d) & 0xffffffff; h ^= h >> 15
    return h or 1


class NativeDadRunner:
    def __init__(self, num_envs, *, max_steps=20000, action_repeat=2, seed=1, autoreset=True, reward_mode='base_v1',
                 combo_budget=3.0, combo_decay=0.5, combo_scale=0.0025, combo_window=400.0,
                 combo_section_bonus=0.5, combo_section_decay=0.75, combo_section_cap=3, combo_min_damage=10.0,
                 combo_rotation_bonus=2.0, combo_rotation=9, combo_length_weight=0.0, combo_clear_bonus=0.0, combo_boss_scale=1.0, combo_boss_hurt=0.0, combo_prefix_bonus=0.0, combo_prefix_ladder=False, combo_juggle_start=False,
                 horse_enemy=False, **kwargs):
        from games.dadnme.combo_reward import FEATURES, COMBO_FAMILIES
        self.combo = reward_mode != 'base_v1'
        self.observation_dim = OBSERVATION_DIM + FEATURES[reward_mode]
        self.combo_stats_dim = 5 + len(COMBO_FAMILIES)  # paid, coverage, hits, accepted, counts, damage
        self.num_envs, self.max_steps, self.action_repeat = num_envs, max_steps, action_repeat
        self.seed_base, self.autoreset = seed, autoreset
        self.dll, self.image = library()
        self.handles = []
        self.episodes = [0]*num_envs
        self.seeds = [0]*num_envs
        self.logs = [[] for _ in range(num_envs)]
        self.frame_counts = [0]*num_envs
        try:
            for _ in range(num_envs):
                handle = self.dll.dad_create(self.image.ctypes.data)
                if not handle:
                    raise MemoryError('Dad n Me environment allocation failed')
                self.handles.append(handle)
                self.dll.dad_horse_config(handle, int(horse_enemy))
                if reward_mode == 'combo_v2':
                    self.dll.dad_combo_config(handle, combo_budget, combo_decay)
                elif reward_mode == 'combo_v3':
                    self.dll.dad_combo_v3_config(handle, combo_scale, combo_window)
                elif reward_mode == 'combo_v4':
                    self.dll.dad_combo_v4_config(handle, combo_section_bonus, combo_section_decay, combo_section_cap,
                                                 combo_min_damage, combo_window)
            if reward_mode == 'combo_v5':
                self.v5 = dict(combo_rotation_bonus=combo_rotation_bonus, combo_rotation=combo_rotation,
                               combo_min_damage=combo_min_damage, combo_window=combo_window,
                               combo_length_weight=combo_length_weight, combo_clear_bonus=combo_clear_bonus,
                               combo_boss_scale=combo_boss_scale, combo_boss_hurt=combo_boss_hurt,
                               combo_prefix_bonus=combo_prefix_bonus, combo_prefix_ladder=combo_prefix_ladder,
                               combo_juggle_start=combo_juggle_start)
                self.configure_v5()
            self.initial = self.reset()
        except BaseException:
            self.close(); raise

    def configure_v5(self, **changes):
        """Set combo_v5 options; each environment uses them from its next episode reset."""
        self.v5.update(changes); v = self.v5
        for handle in self.handles:
            self.dll.dad_combo_v5_config(handle, v['combo_rotation_bonus'], v['combo_rotation'], v['combo_min_damage'],
                                         v['combo_window'], v['combo_length_weight'], v['combo_clear_bonus'],
                                         v['combo_boss_scale'], v['combo_boss_hurt'], v['combo_prefix_bonus'],
                                         int(v['combo_prefix_ladder']), int(v['combo_juggle_start']))

    def _check(self, code, i):
        if code:
            raise RuntimeError(f'Dad n Me native error={code}, detail={self.dll.dad_error_detail(self.handles[i])}, env={i}')

    def _reset_one(self, i, seed, out):
        if not seed:
            self.episodes[i] += 1
            seed = next_seed(self.seed_base, i, self.episodes[i])
        self.seeds[i] = seed
        self._check(self.dll.dad_reset(self.handles[i], seed, self.max_steps, self.action_repeat, fp(out)), i)
        self.logs[i] = [0]*(self.dll.dad_tick(self.handles[i])+1)
        # Reset intro frames are obtained through an inactive transition, which cannot mutate game state.
        stats = np.empty(len(STATS), np.float32)
        self._check(self.dll.dad_step(self.handles[i], 0, 0, fp(out), fp(stats)), i)
        self.frame_counts[i] = int(stats[10])

    def reset(self, seeds=None):
        seeds = [0]*self.num_envs if seeds is None else np.asarray(seeds, dtype=np.uint32)
        if len(seeds) != self.num_envs:
            raise ValueError('Expected one seed per environment')
        out = np.empty((self.num_envs, self.observation_dim), np.float32)
        for i, seed in enumerate(seeds):
            self._reset_one(i, int(seed), out[i])
        return out

    def reseed(self, seed):
        self.seed_base = seed
        self.episodes = [0]*self.num_envs
        return self.reset()

    def step(self, actions, active=None):
        actions = np.asarray(actions)
        if actions.shape != (self.num_envs,) or not np.issubdtype(actions.dtype, np.integer) or np.any((actions<0)|(actions>=ACTIONS)):
            raise ValueError('Expected one action 0..35 per environment')
        active = np.ones(self.num_envs, bool) if active is None else np.asarray(active, dtype=bool)
        if active.shape != (self.num_envs,):
            raise ValueError('Expected one active flag per environment')
        obs = np.empty((self.num_envs, self.observation_dim), np.float32)
        final = np.empty_like(obs); stats = np.empty((self.num_envs, len(STATS)), np.float32)
        combo_stats = np.empty((self.num_envs, self.combo_stats_dim), np.float32) if self.combo else None
        directions = (0,8,24,16,48,32,36,4,12)
        # Row pointers by address arithmetic: ndarray.ctypes.data_as costs several microseconds per call.
        pointer = C.POINTER(C.c_float)
        final_base, final_stride = final.ctypes.data, final.strides[0]
        stats_base, stats_stride = stats.ctypes.data, stats.strides[0]
        combo_base, combo_stride = (combo_stats.ctypes.data, combo_stats.strides[0]) if self.combo else (0, 0)
        for i, action in enumerate(actions):
            self._check(self.dll.dad_step(self.handles[i], int(action), int(active[i]),
                C.cast(final_base+i*final_stride, pointer), C.cast(stats_base+i*stats_stride, pointer)), i)
            frames = int(stats[i,10]); mask = directions[action//4] | int(action%4)
            self.logs[i].extend([mask]*(frames-self.frame_counts[i])); self.frame_counts[i] = frames
            if self.combo:
                self.dll.dad_combo_stats(self.handles[i], C.cast(combo_base+i*combo_stride, pointer))
            obs[i] = final[i]
            if active[i] and (stats[i,1] or stats[i,2]) and self.autoreset:
                self._reset_one(i, 0, obs[i])
        return obs, final, np.concatenate((stats, combo_stats), axis=1) if self.combo else stats

    def masks(self, env):
        return self.seeds[env], list(self.logs[env])

    def close(self):
        for h in self.handles:
            self.dll.dad_destroy(h)
        self.handles.clear()
