"""Self first on the canonical left court, plus the actual physical side."""
import numpy as np

PLAYER_FEATURES = ('x','y','y_velocity','diving_direction','lying_down_frames',
                   'animation_frame','animation_delay','normal','jumping',
                   'power_hitting','diving','lying_down','previous_power_key')
BALL_FEATURES = ('x','y','previous_x','previous_y','previous_previous_x',
                 'previous_previous_y','x_velocity','y_velocity','power_hit')
FEATURES = tuple('self.'+x for x in PLAYER_FEATURES) + tuple(
    'opponent.'+x for x in PLAYER_FEATURES) + tuple('ball.'+x for x in BALL_FEATURES) + ('side',)
_PLAYER_LOW = [32,108,-16,-1,-2,0,0,0,0,0,0,0,0]
_PLAYER_HIGH = [400,244,16,1,3,4,5,1,1,1,1,1,1]
LOW = np.array(_PLAYER_LOW*2+[20,0,0,0,0,0,-20,-256,0], dtype=np.float32)
HIGH = np.array(_PLAYER_HIGH*2+[432,252,432,252,432,252,20,256,1], dtype=np.float32)

FIELD_WIDTH = 432
MIRROR_X_INDICES = np.array([0,13,26,28,30])
MIRROR_SIGN_INDICES = np.array([3,16,32])
# Involution on the engine's 18 actions: swap horizontal directions only.
MIRROR_ACTIONS = np.array([0,1,2,4,3,5,7,6,9,8,10,12,11,13,15,14,17,16],dtype=np.int64)


def _sides(sides, count):
    sides = np.asarray(sides)
    if sides.shape != (count,) or not np.isin(sides,[0,1]).all():
        raise ValueError('Expected one physical side (0=left, 1=right) per row')
    return sides


def observation_dim():
    return 36


def observations(raw, sides):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 35:
        raise ValueError('Expected a batch of 35 raw game features')
    sides = _sides(sides,len(raw))
    # Raw already orders self/opponent. Copy so observing either player never
    # mutates the shared physical state or the other player's observation.
    canonical = raw.copy()
    right = sides == 1
    x_indices = np.ix_(right,MIRROR_X_INDICES)
    sign_indices = np.ix_(right,MIRROR_SIGN_INDICES)
    canonical[x_indices] = FIELD_WIDTH-canonical[x_indices]
    canonical[sign_indices] *= -1
    # Fixed affine scaling, never fitted on evaluation or changed while learning.
    # No clipping: reflected ball x can be below LOW[26]; retain that information.
    normalized = 2*(canonical-LOW)/(HIGH-LOW)-1
    side_feature = np.where(sides == 0, -1., 1.).astype(np.float32)
    return np.concatenate((normalized, side_feature[:, None]), axis=1)


def actions_to_world(actions, sides):
    """Canonical policy actions -> physical actions; -1 keeps builtin AI control."""
    actions = np.asarray(actions)
    if actions.ndim != 1 or not np.issubdtype(actions.dtype,np.integer):
        raise ValueError('Expected a one-dimensional integer action batch')
    sides = _sides(sides,len(actions))
    if np.any(actions < -1) or np.any(actions >= len(MIRROR_ACTIONS)):
        raise ValueError('Actions are 0..17, or -1 for builtin AI')
    result = actions.copy()
    right_policy = (sides == 1) & (actions >= 0)
    result[right_policy] = MIRROR_ACTIONS[actions[right_policy]]
    return result
