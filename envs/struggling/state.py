"""EDIT HERE: Struggling's policy state, in clearly named groups.

Edit SCALARS or GROUPS to remove/reorder inputs. Add a calculation in encode()
for a new scalar. Observation/model dimensions follow the declared layout.
Physical motion/callback state remains in games/struggling/simulator/engine.py.
"""

# === 1. Scalar policy inputs, in output order ===
SCALARS = ('(y-365)/365', 'dy/45', '(tx-200)/640', 'ty/480', 'speed/27',
           'level/6', 'count/LIMITS[level]', 'nextway/150', 'button', 'click', 'rotation/180')

# === 2. Categorical/geometric blocks, in output order ===
GROUPS = ('scalars', 'mode', 'character', 'rope', 'pose', 'blocks', 'queue', 'queue_length')
MODE_NAMES = ('run', 'jump', 'shoot', 'rope', 'spin')
CHARACTER_NAMES = ('off', 'run', 'normal_ballistic', 'spin_ballistic')
ROPE_NAMES = ('off', 'shooting', 'attached')
POSE_NAMES = MODE_NAMES
BLOCK_SLOTS = 6
QUEUE_SLOTS = 27

def feature_names():
    groups = {
        'scalars': list(SCALARS),
        'mode': [f'mode.{s}' for s in MODE_NAMES],
        'character': [f'character.{s}' for s in CHARACTER_NAMES],
        'rope': [f'rope.{s}' for s in ROPE_NAMES],
        'pose': [f'pose.{s}' for s in POSE_NAMES],
        'blocks': [name for j in range(BLOCK_SLOTS) for name in
                   [*[f'block[{j}].type{k}' for k in range(1,5)], f'block[{j}].(x-200)/150']],
        'queue': [f'queue[{j}].type{k}' for j in range(QUEUE_SLOTS) for k in range(1,5)],
        'queue_length': ['queue_length/27'],
    }
    return tuple(name for group in GROUPS for name in groups[group])

def observation_dim():
    return len(feature_names())

# === 3. Calculations and normalization; no reward/reset/physics ===
def encode(s):
    import numpy as np
    import torch
    from games.struggling.simulator.engine import LIMITS, QUEUE_SIZE
    scalars = {
        '(y-365)/365': (s.y-365.)/365., 'dy/45': s.dy/45.,
        '(tx-200)/640': (s.tx-200.)/640., 'ty/480': s.ty/480.,
        'speed/27': s.speed/27., 'level/6': s.level/6.,
        'count/LIMITS[level]': s.count/LIMITS[s.level], 'nextway/150': s.nextway/150.,
        'button': s.button, 'click': s.click, 'rotation/180': s.rotation/180.,
    }
    blocks = np.concatenate((np.eye(5)[s.block_types][..., 1:],
                             ((s.block_x-200.)/150.)[..., None]), axis=2)
    groups = {
        'scalars': (np.stack(tuple(scalars[name] for name in SCALARS), axis=1) if SCALARS else np.empty((s.num_envs,0))),
        'mode': np.eye(5)[s.mode], 'character': np.eye(4)[s.character],
        'rope': np.eye(3)[s.rope], 'pose': np.eye(5)[s.pose],
        'blocks': blocks.reshape(s.num_envs, -1),
        'queue': np.eye(5)[s.queue][..., 1:].reshape(s.num_envs, -1),
        'queue_length': (s.queue_length/QUEUE_SIZE)[:, None],
    }
    obs = np.concatenate(tuple(groups[name] for name in GROUPS), axis=1).astype(np.float32)
    return torch.as_tensor(obs, device=s.device)
