"""Batched original QWOP JavaScript/Box2D environment for the common trainers."""

from runtime.paths import PROJECT_ROOT, resource_path

import hashlib
import math

ROOT = PROJECT_ROOT
from envs.qwop.html.state import observation_dim
OBSERVATION_DIM = observation_dim()
BEST_CRITERION = "all_clean_landings_min_mean_finish_time"
RUN_BEST_CRITERION = "max_mean_episode_return"


def is_better_qwop_evaluation(metrics, previous):
    """Run maximizes mean return; legacy tasks keep clean-landing selection."""
    if metrics.get('best_criterion') == RUN_BEST_CRITERION:
        def valid(value):
            return (value is not None and value.get('best_criterion') == RUN_BEST_CRITERION
                    and isinstance(value.get('ep_return'), (int, float)) and math.isfinite(value['ep_return']))
        return valid(metrics) and (not valid(previous) or metrics['ep_return'] > previous['ep_return'])
    def eligible(value):
        seconds = value.get("finish_time_seconds")
        return (value.get("best_criterion") == BEST_CRITERION
                and value.get("clear_rate") == 1.0
                and value.get("terminated") and not value.get("truncated")
                and seconds is not None and math.isfinite(seconds) and seconds > 0)
    return (eligible(metrics) and (previous is None or not eligible(previous)
            or metrics["finish_time_seconds"] < previous["finish_time_seconds"]))


def source_metadata():
    paths = [resource_path('RL/assets/qwop/QWOP.min.js'), resource_path('RL/assets/qwop/assetbundle.parcel'),
             resource_path('RL/qwop_engine.cjs'), resource_path('RL/qwop_fast.js'), resource_path('RL/qwop_fast.py'), resource_path('RL/qwop_chrome.py'),
             resource_path('RL/qwop_worker.js'), resource_path('RL/qwop_worker_pool.js'), resource_path('RL/qwop_multiprocess.py'),
             resource_path('RL/qwop_process_runner.py'), resource_path('RL/qwop_chrome_runtime.py'), resource_path('RL/qwop_source.py')]
    paths.extend([resource_path('envs/qwop/html/tasks.py'),resource_path('games/qwop/html/runtimes/__init__.py'),resource_path('RL/qwop_reward.js'),
                  resource_path('envs/qwop/html/native_state.js'),resource_path('envs/qwop/html/state.py'),resource_path('envs/qwop/html/reward.py')])
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}




class VectorQWOPEnv:
    """Chrome default matches the original runtime; older runtimes remain explicit."""
    observation_dim = OBSERVATION_DIM
    action_dim = 16

    def __new__(cls, num_envs, config, device, *, backend=None):
        from envs.qwop.html.state import ObservationEnv
        return ObservationEnv(_make_native(num_envs, config, device, backend=backend), config)


def _make_native(num_envs, config, device, *, backend=None):
    if not all(resource_path('RL/assets/qwop') .joinpath(name).is_file() for name in ('QWOP.min.js','assetbundle.parcel')):
        raise RuntimeError('Missing original QWOP assets; run flashgame-rl fetch-qwop')
    if config.qwop_reward_mode=='landing_dense':
        from dataclasses import replace
        from envs.qwop.html.tasks import LandingDenseEnv
        base=_make_native(num_envs,replace(config,qwop_reward_mode='completion_time'),device,backend=backend)
        return LandingDenseEnv(base,config)
    if config.qwop_reward_mode=='completion_priority':
        from dataclasses import replace
        from envs.qwop.html.tasks import CompletionPriorityEnv
        base=_make_native(num_envs,replace(config,qwop_reward_mode='completion_time'),device,backend=backend)
        return CompletionPriorityEnv(base,config)
    if config.qwop_reward_mode=='bounded_progress':
        from dataclasses import replace
        from envs.qwop.html.tasks import BoundedProgressEnv
        base=_make_native(num_envs,replace(config,qwop_reward_mode='completion_time',
                 qwop_bounded_learning_scale=1.),device,backend=backend)
        return BoundedProgressEnv(base,config)
    if config.qwop_reward_mode=='completion_distance':
        from dataclasses import replace
        from envs.qwop.html.tasks import CompletionDistanceEnv
        base=_make_native(num_envs,replace(config,qwop_reward_mode='completion_time'),device,backend=backend)
        return CompletionDistanceEnv(base,config)
    if backend is not None and backend != 'chrome':
        from dataclasses import replace
        config = replace(config, qwop_backend=backend, qwop_workers=1, qwop_worker_mode='thread')
    backend = backend or getattr(config, 'qwop_backend', 'chrome')
    if backend == 'chrome':
        if config.qwop_worker_mode == 'process':
            from envs.qwop.html.backends import VectorProcessQWOPEnv
            env = VectorProcessQWOPEnv(num_envs, config, device)
        else:
            from envs.qwop.html.backends import VectorChromeQWOPEnv
            env = VectorChromeQWOPEnv(num_envs, config, device)
        if config.qwop_action_repeat > 1:
            from envs.qwop.html.tasks import RepeatQWOPEnv
            env = RepeatQWOPEnv(env,config)
        return env
    if backend == 'node':
        from envs.qwop.html.backends import VectorQWOPReferenceEnv
        return VectorQWOPReferenceEnv(num_envs, config, device)
    if backend != 'embedded':
        raise ValueError('Unknown QWOP backend')
    from envs.qwop.html.backends import VectorEmbeddedQWOPEnv
    return VectorEmbeddedQWOPEnv(num_envs, config, device)


