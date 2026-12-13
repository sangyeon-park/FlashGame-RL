"""EDIT HERE: policy inputs, independent of native engine transport/rewards.

FEATURES controls inclusion/order. SCALES applies optional multipliers AFTER
native normalization. encode() is also the place for new derived features.
The native export stays fixed so task rewards never read a reordered input.
"""
from functools import lru_cache

PARTS = ('torso','head','leftArm','leftCalf','leftFoot','leftForearm','leftThigh',
         'rightArm','rightCalf','rightFoot','rightForearm','rightThigh','hurdleBase','hurdleTop')
JOINTS = ('neck','leftShoulder','leftElbow','leftHip','leftKnee','leftAnkle',
          'rightShoulder','rightElbow','rightHip','rightKnee','rightAnkle','hurdleJoint')

def native_feature_names():
    names = []
    for part in PARTS:
        names += [f'{part}.{field}' for field in ('x/1000' if part=='torso' else '(x-torso_x)/10',
                   'y/10','angle/pi','sin(angle)','cos(angle)','vx/20','vy/20','angular_velocity/10')]
    for joint in JOINTS:
        names += [f'{joint}.{field}' for field in ('angle/pi','relative_angular_velocity/10','motor_speed/10',
                   'lower_angle/pi','upper_angle/pi','motor_enabled','limit_enabled','pivot_force_x/100',
                   'pivot_force_y/100','motor_force/100','limit_force/100')]
    names += [f'contact.track.{part}' for part in PARTS]+[f'contact.hurdle.{part}' for part in PARTS]
    names += ['camera_x/20000']+[f'floor[{j}].x/1000' for j in range(3)]
    names += ['QDown','WDown','ODown','PDown','jumped','jumpLanded','fallen','gameEnded','started']
    return tuple(names+['score/100','scoreTime/3000','frame/(limit or 7500)'])

NATIVE_FEATURES = native_feature_names()
NATIVE_OBSERVATION_DIM = len(NATIVE_FEATURES)

# === 1. Policy inputs: edit selection/order and multipliers here ===
# Keep the native 288-field transport/reward ABI. The policy sees 253 fields.
# Angles remain unwrapped; sin/cos are deterministic functions of those angles.
# Keys are overwritten by the next action. Flat floor tiles only translate in x.
EXCLUDED_FEATURES = frozenset(
    [f'{part}.{field}' for part in PARTS for field in ('sin(angle)', 'cos(angle)')]
    + ['QDown', 'WDown', 'ODown', 'PDown']
    + [f'floor[{j}].x/1000' for j in range(3)]
)
FEATURES = tuple(name for name in NATIVE_FEATURES if name not in EXCLUDED_FEATURES)
SCALES = {}  # Example: {'torso.vx/20': 2.0}

def feature_names(features=None):
    return tuple(FEATURES if features is None else features)

def observation_dim(features=None):
    return len(feature_names(features))

# === 2. Policy encoding / derived features ===
def derived_features(native):
    """Add named (N,) tensors here, then include those names in FEATURES.

    Example: {'torso.speed': (native[:,5].square()+native[:,6].square()).sqrt()}
    Values start from native normalized fields; choose their units explicitly.
    """
    return {}

@lru_cache(maxsize=32)
def _projection_index(names, selected, device):
    # Avoid repeated schema searches and device allocations on every physics step.
    import torch
    return torch.tensor(tuple(names.index(name) for name in selected), dtype=torch.long, device=device)

def encode(native, features=None):
    # Legacy native-layout checkpoints keep their original input exactly.
    if is_native_layout(features):
        return native
    import torch
    names = NATIVE_FEATURES
    derived = derived_features(native)
    if derived:
        columns = tuple(derived[name] if name in derived else native[...,names.index(name)]
                        for name in feature_names(features))
        obs = torch.stack(columns, dim=-1).to(native.dtype)
    else:
        index = _projection_index(names, feature_names(features), str(native.device))
        obs = native.index_select(-1, index)
    if SCALES:
        scales = torch.tensor([SCALES.get(name, 1.) for name in feature_names(features)], device=native.device, dtype=obs.dtype)
        obs = obs*scales
    return obs

def is_native_layout(features=None):
    return tuple(FEATURES if features is None else features) == NATIVE_FEATURES and not SCALES

# === 3. Environment adapter: one final projection AFTER every reward wrapper ===
class ObservationEnv:
    def __init__(self, base, config):
        self.base, self.config = base, config
        self.features = tuple(FEATURES if config.qwop_observation_features is None else config.qwop_observation_features)
        self.observation_dim = observation_dim(self.features)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def reset(self):
        return encode(self.base.reset(), self.features)

    def step(self, actions, **kwargs):
        from dataclasses import replace
        outcome = self.base.step(actions, **kwargs)
        if is_native_layout(self.features):
            return outcome
        return replace(outcome, obs=encode(outcome.obs, self.features),
                       final_obs=None if outcome.final_obs is None else encode(outcome.final_obs, self.features))

    def close(self):
        self.base.close()
