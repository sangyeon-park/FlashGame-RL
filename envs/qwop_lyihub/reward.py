"""Exact HTML5/Flash scalar reward, requiring physical telemetry the DLL lacks.

This is deliberately not wired to native observations using estimated masses,
torso-for-COM substitutions, action-for-torque estimates, or constant control.
"""
import math

REQUIRED_TELEMETRY=('body_masses','body_velocity_x','motor_torques','motor_torque_caps',
                    'floor_top','head_y','torso_angle')
PUBLIC_DLL_REWARD_TELEMETRY=('body_velocity_x','head_y','torso_angle')

def torso_position_m(raw_observation):
    """Continuous torso world x from fixed100m goal and camera-relative fields.

    raw[63]=(40000-view_target_x)/40, raw[25]=(torso_x-view_target_x)/40.
    This is not the0.1m-rounded native score, nor the historical maximum score.
    """
    return 100.+(float(raw_observation[25])-float(raw_observation[63]))*.1

def displacement_upright_speed(previous,current,target_speed=3.,*,curve='square'):
    """User-selected proxy task: height=control=1; keep the original upright.

    One actual native step equals1/30 race second. No smoothing, clipping of
    observations, progress bonus, failure penalty, or terminal bonus is added.
    """
    if not math.isfinite(target_speed) or target_speed<=0:raise ValueError('Invalid target speed')
    speed=30.*(torso_position_m(current)-torso_position_m(previous))
    upright=max(0.,min((1.-math.sin(float(current[27])))/1.9,1.))
    ratio=max(0.,min(speed/target_speed,1.))
    if curve=='square':move=ratio**2
    elif curve=='linear':move=(1.+5.*ratio)/6.
    else:raise ValueError('Unknown displacement speed reward curve')
    return dict(reward=upright*move,speed_mps=speed,upright=upright,move=move,height=1.,control=1.)

def require_telemetry(available):
    missing=sorted(set(REQUIRED_TELEMETRY)-set(available))
    if missing:
        raise RuntimeError('Exact humanoid+speed reward needs unavailable DLL telemetry: '+', '.join(missing))

def humanoid_speed_factors(*,body_masses,body_velocity_x,motor_torques,motor_torque_caps,
                          floor_top,head_y,torso_angle,target_speed=3.,head_height=1.3,
                          speed_baseline=0.,control_margin_ratio=1.):
    """Native positions in physics units; native linear velocity; radians.

    Caller must supply12 actual masses/velocities,6 solved motor torques/caps,
    and the actual floor surface/head world y. Values must come from the backend.
    """
    values=[*body_masses,*body_velocity_x,*motor_torques,*motor_torque_caps,
            floor_top,head_y,torso_angle,target_speed,head_height,control_margin_ratio,speed_baseline]
    if not all(math.isfinite(float(v)) for v in values):raise ValueError('Nonfinite reward telemetry')
    if len(body_masses)!=12 or len(body_velocity_x)!=12 or len(motor_torques)!=6 or len(motor_torque_caps)!=6:
        raise ValueError('Expected12 body channels and6 motor channels')
    if any(m<=0 for m in body_masses) or any(c<=0 for c in motor_torque_caps) or min(target_speed,head_height,control_margin_ratio)<=0:
        raise ValueError('Reward scales, masses and caps must be positive')
    height=(floor_top-head_y)/10
    speed=.12*sum(m*v for m,v in zip(body_masses,body_velocity_x))/sum(body_masses)
    deficit=max(head_height-height,0)/head_height*4
    height_factor=math.exp(-math.log(10)*deficit*deficit)
    upright=max(0.,min((-math.sin(torso_angle)+1)/1.9,1.))
    quality=sum(max(0.,1-(torque/(cap*control_margin_ratio))**2) for torque,cap in zip(motor_torques,motor_torque_caps))/6
    control=.8+.2*quality
    ratio=max(0.,min(speed/target_speed,1.))
    move=speed_baseline+(1-speed_baseline)*ratio*ratio
    return dict(height=height_factor,upright=upright,control=control,move=move,
                speed_mps=speed,head_height_m=height,reward=height_factor*upright*control*move)
