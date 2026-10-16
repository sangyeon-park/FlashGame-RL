"""User-selected TensorBoard metrics, gated by game, algorithm and features."""

from runtime.paths import PROJECT_ROOT, resource_path

TRAIN_TAGS = {key: f"train/{key}" for key in (
    "iteration", "global_step", "episodes", "episode_return", "score", "epsilon", "learning_rate", "loss",
    "td_loss", "total_loss", "sigreg_loss", "sigreg_weighted_loss", "sigreg_real_loss",
    "sigreg_imaginary_loss", "mean_q", "mean_v", "elapsed_seconds", "v_min", "v_max",
    "evaluation_seconds", "timesteps_per_second", "recent_clear_rate", "policy_loss",
    "value_loss", "policy_entropy", "approx_kl", "clip_fraction", "explained_variance", "rollout_terminal_coverage")}
TRAIN_TAGS.update({key: f"plasticity/{key}" for key in (
    "effective_rank", "dormant_neuron_ratio", "average_unit_sign_entropy",
    "dormant_neuron_ratio_layer_1", "dormant_neuron_ratio_layer_2",
    "average_unit_sign_entropy_layer_1", "average_unit_sign_entropy_layer_2",
    "weight_norm_actor", "weight_norm_critic")})
EVAL_TAGS = {key: f"eval/{key}" for key in (
    "iteration", "global_step", "frames", "q", "score", "ep_return",
    "action_entropy", "elapsed_seconds", "v_min", "v_max", "clear_rate")}


def training_tags(game, algorithm, sigreg=False):
    tags = dict(TRAIN_TAGS)
    if game != "walk-the-stork":
        for key in ("v_min", "v_max"):
            tags.pop(key)
    if game not in ("struggling", "qwop"):
        tags.pop("recent_clear_rate")
    if algorithm == "ppo":
        for key in ("epsilon", "td_loss", "mean_q"):
            tags.pop(key)
    else:
        for key in ("mean_v", "policy_loss", "value_loss", "policy_entropy",
                    "approx_kl", "clip_fraction", "explained_variance", "weight_norm_actor", "rollout_terminal_coverage"):
            tags.pop(key)
    if not sigreg:
        for key in list(tags):
            if key.startswith("sigreg_"):
                tags.pop(key)
    return tags


def evaluation_tags(game):
    tags = {key: tag for key, tag in EVAL_TAGS.items()
            if not (game != "walk-the-stork" and key in ("v_min", "v_max"))
            and not (game not in ("struggling", "qwop") and key == "clear_rate")}
    if game == "qwop":
        tags.pop("q")
        tags.update(finish_time_seconds="eval/finish_time_seconds",
                    time_100m_seconds="eval/time_100m_seconds", distance_m="eval/distance_m",
                    mean_step_reward="eval/mean_step_reward")
        tags.update(humanoid_ep_return='eval/humanoid_ep_return',time_cost_total='eval/time_cost_total')
    return tags


def prepare_training_row(row, algorithm):
    row = dict(row)
    if algorithm == "ppo":
        row["mean_v"] = row.get("mean_value", row.get("mean_v"))
        row["weight_norm_actor"] = row.get("weight_norm_final", row.get("weight_norm_actor"))
        row["weight_norm_critic"] = row.get("weight_norm_value_head", row.get("weight_norm_critic"))
    else:
        row["weight_norm_critic"] = row.get("weight_norm_final", row.get("weight_norm_critic"))
    return row


def log_scalars(writer, row, tags, global_step):
    for field, tag in tags.items():
        value = row.get(field)
        if value is not None and value != "":
            writer.add_scalar(tag, float(value), global_step)
