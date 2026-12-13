"""Versioned policy encoding only; native Flash observations remain untouched.

Both engines export motor target speed / 10. HTML5 has zero neck/ankle
targets and ordinary elbow command caches in {-1, 0, 1}. Flash additionally
overwrites disabled spring targets with +/-1e6. Those are not velocities.
Remove this out-of-scale cache rather than clipping it into a false command.
We match HTML5 units/ranges, not its history-dependent elbow cache contents.
"""
import torch
from envs.qwop.html.state import NATIVE_FEATURES, JOINTS, encode as project

RAW_ENCODING = 'raw_v0'
HTML5_MOTOR_ENCODING = 'html5_motor_scale_v1'


def encode(native, features, encoding):
    if encoding == RAW_ENCODING:
        return project(native, features)
    if encoding != HTML5_MOTOR_ENCODING:
        raise ValueError(f'Unknown Flash policy encoding: {encoding}')
    # Clone before cleanup: reward, terminal stats and parity tools use raw ABI.
    cleaned = native.clone()
    for joint in JOINTS:
        speed = NATIVE_FEATURES.index(joint+'.motor_speed/10')
        enabled = NATIVE_FEATURES.index(joint+'.motor_enabled')
        disabled = native[..., enabled] == 0
        if joint in ('leftElbow', 'rightElbow'):
            # Keep ordinary +/-10 commands (already /10); drop spring caches.
            disabled = disabled & (native[..., speed].abs() > 1)
        cleaned[..., speed] = torch.where(disabled, 0., native[..., speed])
    return project(cleaned, features)
