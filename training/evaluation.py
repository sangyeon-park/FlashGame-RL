"""Game-specific original-start evaluation and isolated random baselines."""
import copy
import time
from dataclasses import replace
import numpy as np
import torch
from configs.schema import EnvConfig
from envs.walk_the_stork.env import observations
from envs.walk_the_stork import state as state_definition
from envs.walk_the_stork import reward as reward_definition
from games.walk_the_stork.simulator.physics import transition
@torch.no_grad()
def evaluate(model, env_config, random_policy=False):
    if env_config.game not in ('walk-the-stork','struggling','qwop'):
        from envs.registry import game_definition
        return game_definition(env_config.game).evaluate(model,env_config,random_policy=random_policy)
    if env_config.game == "qwop":
        from training.evaluators.qwop import evaluate_qwop
        return evaluate_qwop(model, env_config, random_policy)
    if env_config.game == "struggling":
        from training.evaluators.struggling import evaluate_struggling
        return evaluate_struggling(model, env_config, random_policy)
    # Batch size one is measured on CPU; no OS input/rendering is involved.
    policy = copy.deepcopy(model).cpu().eval() if model is not None else None
    dtype = getattr(torch, env_config.physics_dtype)
    state = torch.tensor([state_definition.INITIAL_STATE], dtype=dtype)
    xx = xs = 0.
    frames = safe_frames = 0
    total_reward = 0.
    minimum_margin = 95.
    v_min = v_max = 1.
    action_counts = [0, 0, 0]
    started = time.perf_counter()
    while True:
        action = (int(torch.randint(0, 3, ()).item()) if random_policy
                  else int(policy(observations(state, env_config.observation_divisor))
                           .argmax(dim=1).item()))
        action_counts[action] += 1
        xx += xs
        xs = state[0, 2].item() * 3.
        state, terminated = transition(state, torch.tensor([action]))
        frames += 1
        dead = terminated.item()
        total_reward += float(reward_definition.frame_reward(terminated, env_config, state=state, actions=torch.tensor([action]), dtype=torch.float64)[0])
        b = state[0, 0].item()
        velocity = state[0, 1].item()
        v_min = min(v_min, velocity)
        v_max = max(v_max, velocity)
        if not dead and -110 <= b <= 80:
            safe_frames += 1
            minimum_margin = min(minimum_margin, b+110., 80.-b)
        capped = (env_config.eval_max_steps is not None
                  and frames >= env_config.eval_max_steps and not dead)
        if dead or capped:
            break
    probabilities = np.array(action_counts)/frames
    nonzero = probabilities[probabilities > 0]
    return dict(frames=frames, safe_frames=safe_frames, q=state[0, 2].item(),
        distance_m=int(xx/550.*3.), score=int(xx/550.*3.), ep_return=total_reward,
        minimum_safe_margin=minimum_margin, terminated=bool(dead),
        v_min=v_min, v_max=v_max, v_abs_max=max(abs(v_min), abs(v_max)),
        truncated=bool(capped), action_counts=action_counts,
        action_entropy=float(-(nonzero*np.log(nonzero)).sum()),
        elapsed_seconds=time.perf_counter()-started,
        scope="single model-only episode from original start; no SWF playback")


@torch.no_grad()
def evaluate_random_baseline(env_config, episodes=100, seed=10001):
    """Average complete random-policy episodes, isolated from the training RNG."""
    started = time.perf_counter()
    if env_config.game == "qwop":
        from training.evaluators.qwop import evaluate_qwop
        metrics = evaluate_qwop(None, replace(env_config, eval_episodes=episodes), True, seed)
        mean_return = metrics["ep_return"]
    elif env_config.game == "struggling":
        from training.evaluators.struggling import evaluate_struggling
        metrics = evaluate_struggling(None, replace(env_config, eval_episodes=episodes), True, seed)
        mean_return = metrics["ep_return"]
    elif env_config.game not in ('walk-the-stork','struggling','qwop'):
        from envs.registry import game_definition
        metrics=game_definition(env_config.game).evaluate(None,replace(env_config,eval_episodes=episodes),random_policy=True,seed=seed)
        mean_return=metrics['ep_return']
    else:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            mean_return = float(np.mean([evaluate(None, env_config, True)["ep_return"]
                                         for _ in range(episodes)]))
    return dict(ep_return=mean_return, evaluation_episodes=episodes, evaluation_seed=seed,
                elapsed_seconds=time.perf_counter()-started)

