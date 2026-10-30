"""Versioned policy observation order; compact state, not a solver snapshot."""
BODIES = ('body1', 'body2', 'body3', 'body4', 'head',
    'rfleg1', 'rfleg2', 'rfleg3', 'rfleg4', 'lfleg1', 'lfleg2', 'lfleg3', 'lfleg4',
    'rbleg1', 'rbleg2', 'rbleg3', 'rbleg4', 'lbleg1', 'lbleg2', 'lbleg3', 'lbleg4',
    'tail1', 'tail2', 'tail3', 'tail4', 'hair1', 'hair2', 'hair3', 'hair4', 'hair5')
BODY_CHANNELS = ('relative_x', 'y', 'angle', 'sin_angle', 'cos_angle', 'vx', 'vy', 'angular_velocity', 'arbiter_count')
MOTORS = tuple(f'j_{prefix}{index}m' for prefix in ('rf', 'lf', 'rb', 'lb', 'b') for index in range(1, 5))
TASK_CHANNELS = ('global_x', 'game_score', 'front_key_count', 'front_keys_in_a_row',
    'lame_mode', 'horse_alive', 'paused', 'controls_enabled', 'ground_contacts',
    'no_contact_frames', 'H', 'J', 'K', 'L', 'elapsed_fraction', 'original_timer')
FEATURES = (tuple(f'{name}.{channel}' for name in BODIES for channel in BODY_CHANNELS)
    + tuple(f'{name}.{channel}' for name in MOTORS for channel in ('rate', 'max_force', 'active'))
    + tuple(f'effector{i}.{channel}' for i in range(4) for channel in ('phase', 'target_phase', 'stand_timer'))
    + TASK_CHANNELS)


def observation_dim():
    return len(FEATURES)
