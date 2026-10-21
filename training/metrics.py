"""Rollout-based diagnostics following AID Appendix G.1.2 and its references.

Rank: Kumar et al. (2020), srank at delta=.01, uncentered post-ReLU
penultimate features, singular values (not their squares).
Dormancy: Sokar et al. (2023), normalized mean absolute post-activation,
tau=0 as in AID. Sign entropy: binary positive/nonpositive pre-ReLU sign,
base-2 Shannon entropy, following Lewandowski et al. (2024)'s explanation.
"""

from runtime.paths import PROJECT_ROOT, resource_path

import math
import time

import torch
from torch import nn


@torch.no_grad()
def weight_norms(model):
    """Frobenius norms of weight parameters, excluding normalization and biases.

    Includes the output layer. The total is the L2 norm of the concatenated
    eligible weights, not a sum/average of per-layer norms.
    """
    normalization_types = (nn.modules.batchnorm._BatchNorm, nn.LayerNorm,
                           nn.GroupNorm, nn.modules.instancenorm._InstanceNorm)
    if hasattr(nn, "RMSNorm"):
        normalization_types += (nn.RMSNorm,)
    names, squared_norms = [], []
    seen = set()
    for name, module in model.named_modules():
        if isinstance(module, normalization_types):
            continue
        for parameter_name, parameter in module.named_parameters(recurse=False):
            if parameter_name != "weight" or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            names.append("weight_norm_" + (name.replace(".", "_") or "root"))
            squared_norms.append(parameter.detach().double().square().sum())
    if not squared_norms:
        return {"weight_norm": 0.0}
    norms = torch.stack(squared_norms).sqrt().cpu().tolist()
    result = dict(zip(names, norms))
    result["weight_norm"] = math.sqrt(math.fsum(value * value for value in norms))
    return result


def effective_rank(features, delta=0.01):
    singular = torch.linalg.svdvals(features.to(dtype=torch.float64, device="cpu"))
    total = singular.sum()
    if total == 0:
        return 0
    target = (1-delta)*total
    return min(int(torch.searchsorted(singular.cumsum(0), target).item())+1, len(singular))


def unit_statistics(preactivation, activation):
    preactivation = preactivation.to(dtype=torch.float64, device="cpu")
    activation = activation.to(dtype=torch.float64, device="cpu")
    mean_absolute = activation.abs().mean(0)
    layer_mean = mean_absolute.mean()
    scores = mean_absolute/layer_mean if layer_mean > 0 else torch.zeros_like(mean_absolute)
    dormant = (scores <= 0).double()
    positive_probability = (preactivation > 0).double().mean(0)
    # xlogy implements 0*log(0)=0, preserving exactly zero entropy at p=0/1.
    entropy = -(torch.special.xlogy(positive_probability, positive_probability)
                + torch.special.xlogy(1-positive_probability, 1-positive_probability))/math.log(2.)
    return dormant, entropy


@torch.no_grad()
def measure_plasticity(model, rollout_observations, rng):
    """Sample up to 256 observations without replacement from the latest rollout.

    Uses a separate numpy Generator, never the training RNG. Forward hooks and
    module modes are restored even on failure; gradients and weights are untouched.
    SVD/reductions use CPU float64 on float32 model activations.
    """
    if hasattr(model, 'court_models'):
        return measure_court_plasticity(model, rollout_observations, rng)
    if hasattr(model, "actor") and hasattr(model, "critic"):
        return measure_actor_critic_plasticity(model, rollout_observations, rng)
    started = time.perf_counter()
    observations = rollout_observations.detach().reshape(-1, rollout_observations.shape[-1])
    sample_size = min(256, len(observations))
    if not sample_size:
        raise ValueError("Cannot measure plasticity on an empty rollout")
    indices = torch.as_tensor(rng.choice(len(observations), sample_size, replace=False),
                              dtype=torch.long, device=observations.device)
    sampled = observations[indices]
    hidden = []
    handles = []
    modes = [(module, module.training) for module in model.modules()]

    def capture(module, inputs, output):
        hidden.append((inputs[0].detach().clone(), output.detach().clone()))

    try:
        model.eval()
        modules=(model.diagnostic_activations() if hasattr(model,"diagnostic_activations") else model.linear.modules())
        activation_types=getattr(model,'diagnostic_activation_types',(nn.ReLU,))
        for module in modules:
            if isinstance(module, activation_types):
                handles.append(module.register_forward_hook(capture))
        devices=sorted({p.device.index for p in model.parameters() if p.is_cuda})
        with torch.random.fork_rng(devices=devices):
            model.forward_features(sampled)
    finally:
        for handle in handles:
            handle.remove()
        for module, training in modes:
            module.training = training
    if not hidden:
        raise ValueError("No diagnostic hidden activation layers found")
    result = {}
    dormant_units, entropies = [], []
    for index, (pre, post) in enumerate(hidden, 1):
        dormant, entropy = unit_statistics(pre, post)
        result[f"dormant_neuron_ratio_layer_{index}"] = dormant.mean().item()
        result[f"average_unit_sign_entropy_layer_{index}"] = entropy.mean().item()
        if getattr(model,'diagnostic_activation_types',None)==(nn.Tanh,):
            result[f"tanh_saturation_ratio_layer_{index}"]=(post.abs()>=.99).double().mean().item()
        dormant_units.append(dormant)
        entropies.append(entropy)
    result.update(effective_rank=effective_rank(hidden[-1][1]),
                  dormant_neuron_ratio=torch.cat(dormant_units).mean().item(),
                  average_unit_sign_entropy=torch.cat(entropies).mean().item(),
                  plasticity_sample_size=sample_size)
    result.update(weight_norms(model))
    result["plasticity_seconds"] = time.perf_counter()-started
    return result


@torch.no_grad()
def measure_court_plasticity(model, rollout_observations, rng):
    """At most 256 recent observations total, then court-local diagnostics."""
    started = time.perf_counter()
    observations = rollout_observations.detach().reshape(-1, rollout_observations.shape[-1])
    count = min(256, len(observations))
    if not count:
        raise ValueError('Cannot measure plasticity on an empty rollout')
    indices = torch.as_tensor(rng.choice(len(observations), count, replace=False),
                              dtype=torch.long, device=observations.device)
    sampled = observations[indices]
    result, weighted = {}, []
    for index, (side, network) in enumerate(model.court_models.items()):
        mask = sampled[:, -1] == (-1 if index == 0 else 1)
        number = int(mask.sum())
        result[side+'_plasticity_sample_size'] = number
        if number:
            local = measure_plasticity(network, sampled[mask, :35], rng)
            result.update({side+'_'+key: value for key, value in local.items()})
            weighted.append((number, local))
    for key in ('effective_rank', 'dormant_neuron_ratio', 'average_unit_sign_entropy'):
        result[key] = sum(n*local[key] for n, local in weighted) / count
    result.update(weight_norms(model))
    result.update(plasticity_sample_size=count, plasticity_seconds=time.perf_counter()-started)
    return result


@torch.no_grad()
def measure_actor_critic_plasticity(model, rollout_observations, rng):
    """Same definitions for both PPO Tanh branches; unqualified rank is actor rank."""
    started = time.perf_counter()
    observations = rollout_observations.detach().reshape(-1, rollout_observations.shape[-1])
    sample_size = min(256, len(observations))
    if not sample_size:
        raise ValueError("Cannot measure plasticity on an empty rollout")
    indices = torch.as_tensor(rng.choice(len(observations), sample_size, replace=False),
                              device=observations.device, dtype=torch.long)
    sampled = observations[indices]
    result, units, entropies = {}, [], []
    per_layer = {}
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        for branch in ("actor", "critic"):
            hidden, handles = [], []

            def capture(module, inputs, output):
                hidden.append((inputs[0].detach().clone(), output.detach().clone()))

            try:
                for module in getattr(model, branch).modules():
                    if isinstance(module, (nn.Tanh, nn.ReLU)):
                        handles.append(module.register_forward_hook(capture))
                model.forward_features(sampled, branch)
            finally:
                for handle in handles:
                    handle.remove()
            branch_units, branch_entropies = [], []
            for index, (pre, post) in enumerate(hidden, 1):
                dormant, entropy = unit_statistics(pre, post)
                result[f"dormant_neuron_ratio_{branch}_layer_{index}"] = dormant.mean().item()
                result[f"average_unit_sign_entropy_{branch}_layer_{index}"] = entropy.mean().item()
                branch_units.append(dormant)
                branch_entropies.append(entropy)
                per_layer.setdefault(index, []).append((dormant, entropy))
            result[f"effective_rank_{branch}"] = effective_rank(hidden[-1][1])
            result[f"dormant_neuron_ratio_{branch}"] = torch.cat(branch_units).mean().item()
            result[f"average_unit_sign_entropy_{branch}"] = torch.cat(branch_entropies).mean().item()
            units.extend(branch_units)
            entropies.extend(branch_entropies)
    finally:
        for module, training in modes:
            module.training = training
    for index, statistics in per_layer.items():
        result[f"dormant_neuron_ratio_layer_{index}"] = torch.cat([s[0] for s in statistics]).mean().item()
        result[f"average_unit_sign_entropy_layer_{index}"] = torch.cat([s[1] for s in statistics]).mean().item()
    result.update(effective_rank=result["effective_rank_actor"],
        dormant_neuron_ratio=torch.cat(units).mean().item(),
        average_unit_sign_entropy=torch.cat(entropies).mean().item(),
        plasticity_sample_size=sample_size)
    result.update(weight_norms(model))
    result["plasticity_seconds"] = time.perf_counter()-started
    return result
