"""Readable startup report from the instantiated model, optimizer and run config."""

from runtime.paths import PROJECT_ROOT, resource_path

import textwrap
from pathlib import Path

from torch import nn


def _value(value):
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(_value(item) for item in value) + ")"
    if value is None or isinstance(value, str):
        return str(value)
    # Avoid object addresses, tensors, optimizer state and arbitrary repr output.
    return type(value).__name__


def _layer(module):
    if isinstance(module, nn.Linear):
        return f"Linear {module.in_features} -> {module.out_features}"
    if isinstance(module, nn.LayerNorm):
        return "LayerNorm " + " x ".join(str(size) for size in module.normalized_shape)
    return type(module).__name__


def model_diagram(model, env_config):
    """Describe the actual shared feedforward path without running a forward pass."""
    if not hasattr(model,'linear'):
        return str(model)
    divisor = env_config.observation_divisor
    from envs.walk_the_stork import state as stork_state
    lines = ([f"[Input ({model.linear[1].in_features}): QWOP bodies, joints, contacts, track, phase]"]
             if env_config.game == "qwop" else
             [f"[Input ({model.linear[1].in_features}): struggling full internal state]"]
             if env_config.game == "struggling" else
             [f"[Input ({model.linear[1].in_features}): {', '.join(stork_state.FEATURES)}]"])
    for module in model.linear.children():
        if isinstance(module, (nn.Flatten, nn.Identity)):
            continue
        lines.extend(("    |", f"[{_layer(module)}]"))
    lines.append("    |")
    if hasattr(model, "value_head"):
        lines.extend((f"    +-- [Actor: {_layer(model.final)}] -> policy logits",
                      "    |",
                      f"    +-- [Critic: {_layer(model.value_head)}] -> V(s)"))
    else:
        actions = (f"{model.final.out_features} QWOP key commands" if env_config.game == "qwop" else
                   "released/pressed" if env_config.game == "struggling" else "left/none/right")
        lines.append(f"[{_layer(model.final)}] -> Q(s, {actions})")
        if getattr(model,'output_transform',None) is not None:
            lines.append('[Sigmoid mapped to finite remaining-return bounds: -remaining-Phi .. 1-Phi]')
    return "\n".join(lines)


def _panel(title, lines, width=88):
    border = "+" + "-" * (width + 2) + "+"
    result = [border, "| " + title.ljust(width) + " |", border]
    for line in lines:
        chunks = textwrap.wrap(line, width=width, replace_whitespace=False,
                               drop_whitespace=False) if len(line) > width else [line]
        result.extend("| " + chunk.ljust(width) + " |" for chunk in chunks)
    result.append(border)
    return "\n".join(result)


def format_training_summary(agent, env_config, metadata):
    """Pure formatting: no sampling, graph tracing, mode changes or CUDA work."""
    config = agent.config
    settings = config.to_dict()
    model, optimizer = agent.model, agent.optimizer
    group = optimizer.param_groups[0]
    model_lines = model_diagram(model, env_config).splitlines()
    parameters = list(model.parameters())
    model_lines.extend(("",
        f"Parameters: {sum(p.numel() for p in parameters):,} total / "
        f"{sum(p.numel() for p in parameters if p.requires_grad):,} trainable",
        f"Network dtype: {str(parameters[0].dtype).removeprefix('torch.')}",
        ("Initialization: PyTorch defaults; final bias -4 for finite QWOP bounds"
         if getattr(model,'qwop_completion_q_bounds',False) else
         "Initialization: PyTorch defaults (Linear / optional LayerNorm)"),
        "Training actions: " + ("Categorical policy sampling" if config.algorithm == "ppo"
                                else "epsilon-greedy"),
        (f"Evaluation actions: argmax, {env_config.eval_episodes} original-start episodes"
         if env_config.game in ("struggling", "qwop") else
         "Evaluation actions: argmax, one episode from original start")))

    rows = []

    def section(title, pairs):
        rows.extend(("", f"[{title}]"))
        for key, value in pairs:
            rows.append(f"  {key:<28} : {_value(value)}")

    section("RUN", [("algorithm", config.algorithm.upper()),
        ("device", metadata["device"]), ("gpu", metadata["gpu"]),
        ("run_kind", metadata["run_kind"]), ("seed", config.seed),
        ("torch_initial_seed", metadata["torch_initial_seed"]),
        ("requested_timesteps", metadata["requested_total_timesteps"]),
        ("effective_timesteps", metadata["total_timesteps"]),
        ("rollout_iterations", metadata["total_iterations"]),
        ("results", str(Path(metadata["tensorboard_log_dir"]).parent)),
        ("tensorboard", metadata["tensorboard_log_dir"])])
    displayed = {"algorithm", "seed"}

    def config_section(title, keys, extra=()):
        pairs = [(key, settings[key]) for key in keys if key in settings]
        displayed.update(key for key, _ in pairs)
        section(title, pairs + list(extra))

    config_section("MODEL", ("network_architecture", "hidden_size", "layer_norm"))
    config_section("OPTIMIZATION", ("optimizer", "anneal_lr", "max_grad_norm"),
        (("learning_rate", group["lr"]),
         ("weight_decay", group["weight_decay"]),
         ("decay_scope", metadata["optimizer_info"]["decay_scope"])))
    displayed.update(("learning_rate", "weight_decay", "adam_eps"))
    if "eps" in group:
        rows.append(f"  {'adam_eps':<28} : {_value(group['eps'])}")
        rows.append(f"  {'betas':<28} : {_value(group['betas'])}")
    if config.optimizer == "kron":
        # Show the package's effective defaults as well as our CLI overrides.
        section("KRON DEFAULTS", [(key, value) for key, value in optimizer.defaults.items()
            if key not in ("params", "lr", "weight_decay")])
    config_section("ROLLOUT / UPDATES", ("num_envs", "num_steps", "num_minibatches",
        "update_epochs", "gamma"), (("batch_size", config.batch_size),
        ("minibatch_size", config.batch_size // config.num_minibatches),
        ("optimizer_steps_per_rollout", config.num_minibatches * config.update_epochs)))
    if config.algorithm == "ppo":
        config_section("PPO (update count may decrease with target_kl)",
            ("gae_lambda", "norm_adv", "clip_coef", "clip_vloss", "ent_coef",
             "vf_coef", "target_kl", "torch_deterministic"))
    else:
        config_section("PQN", ("q_lambda", "loss_fn", "start_epsilon",
            "final_epsilon", "exploration_fraction"))
    config_section("SIGREG " + ("ENABLED" if config.sigreg_lambda > 0 else "DISABLED"),
        ("sigreg_lambda", "sigreg_num_slices", "sigreg_num_t", "sigreg_t_max"))
    config_section("LOGGING (intervals in rollout iterations)",
        ("eval_interval", "log_interval", "plasticity_interval"))
    env_settings = env_config.to_dict()
    if env_config.game == "qwop":
        for unused in ("alive_reward", "observation_mode"):
            env_settings.pop(unused)
        if env_config.humanoid_reward:
            for unused in ('death_reward','qwop_time_penalty','qwop_success_reward','qwop_progress_cap',
                           'qwop_potential_scale','qwop_bounded_learning_scale'):
                env_settings.pop(unused)
        env_settings.update(physics_dt=0.04, main_update_dt=1/30,
            reward=(f"{env_config.humanoid_reward_name}: height * upright * control * move - "
                    f"{env_config.qwop_run_reward_definition['time_cost_per_frame']:g}/physical frame; "
                    f"move={env_config.qwop_run_reward_definition['move']}; "
                    f"range={env_config.qwop_run_reward_definition['frame_reward_range']}; "
                    "no terminal settlement; best=max finite mean episode return"
                    if env_config.humanoid_reward else
                    "learning: delta [u+20*clip((u-80)/30,0,1)] -.01/frame +20 clean -5 failure/timeout, u=clip(distance-original_start,0,150); reports /190"
                    if env_config.qwop_reward_mode=='landing_dense' else
                    "learning: delta progress_cap100 -.02/frame +100 native clean -50 failure/timeout; native clean achieves progress100; episode reports /200"
                    if env_config.qwop_reward_mode=='completion_priority' else
                    f"learning reward: {env_config.qwop_bounded_learning_scale:g} * (delta clip(distance-original_start_distance,0,150) -.01/frame +20 native clean -5 failure/timeout)/170; episode reports normalized /170; no terminal refund"
                    if env_config.qwop_reward_mode=='bounded_progress' else
                    "episode return: clean clip((250-seconds)/200,0,1); failure/timeout -1+clip(distance/100,0,1); dense signed progress, no time cost; terminal outcome correction"
                    if env_config.qwop_reward_mode=='completion_distance' else
                    "-1/H per frame; +1 native clean landing; -(H-T)/H failure/timeout; terminal-zero distance potential"
                    if env_config.completion_time_objective else
                    f"capped progress_m - {env_config.qwop_time_penalty}/frame; +{env_config.qwop_success_reward} clean landing; {env_config.death_reward} failure"),
            observation="compact engine state; strict Markov completeness not established",
            evaluation_limit="eval_max_steps or 7500")
    section("ENVIRONMENT (None = no training episode cap)", env_settings.items())
    remaining = [(key, value) for key, value in settings.items() if key not in displayed]
    if remaining:
        section("OTHER", remaining)
    return ("\n" + _panel(config.algorithm.upper() + " MODEL", model_lines) + "\n\n"
        + _panel("HYPERPARAMETERS / RUN SETTINGS", rows[1:]) + "\n")
