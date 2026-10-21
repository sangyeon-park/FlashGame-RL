"""Versioned, fixed affine policy scaling of the unmodified native observation.

No running statistics, clipping, angle wrapping, or physics/task modifications.
The conversion is invertible and identical during training and evaluation.
"""
import math
import numpy as np

ENCODINGS=('raw_v0','physical_units_v1')

def affine_parameters(config):
    """Return z = raw * multiplier + offset, in the upstream channel order."""
    scale=np.ones(config.observation_dim,dtype=np.float32)
    offset=np.zeros_like(scale)
    if config.policy_encoding=='raw_v0':return scale,offset
    if config.policy_encoding!='physical_units_v1':raise ValueError('Unknown LYiHub policy encoding')
    # Native x/y are reference /40. 400 reference units =1 race metre.
    # Camera-relative x -> metres, y -> height above the track in metres.
    for body in range(12):
        start=body*5
        scale[start:start+5]=[.1,-.1,1/math.pi,1/25,1/25]
        offset[start+1]=429.8/400
    # Raw velocity is physics units/physics-second. A physics step is .04s,
    # while the race clock advances1/30s: race m/s = raw_velocity * .12.
    # Dividing velocity by25 makes3 race m/s map to1.
    length={'classic_100m':100.,'hurdle_110m':110.,'long_jump_30m':39.}[config.game_mode]
    scale[60]=1/length
    scale[61]=1/(45. if config.game_mode=='long_jump_30m' else 120.)
    scale[62:64]=1/(10*length)  # world-unit obstacle/goal distances / course length
    return scale,offset

def encode(raw,config):
    values=np.asarray(raw,dtype=np.float32)
    if values.shape[-1]!=config.observation_dim:raise ValueError('LYiHub observation dimension mismatch')
    if config.policy_encoding=='raw_v0':return values.copy()
    scale,offset=affine_parameters(config)
    return values*scale+offset

def decode(encoded,config):
    scale,offset=affine_parameters(config)
    return (np.asarray(encoded,dtype=np.float32)-offset)/scale
