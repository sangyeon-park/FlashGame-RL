"""Bounded parameter-search primitives; no environment creation or training launch.

Population logits are screening computations. A selected candidate must be
verified with the exported single model: batched GEMM rounding is not a native
replay fidelity certificate. The scalar value head is always excluded.
"""

from runtime.paths import PROJECT_ROOT, resource_path
import math

import numpy as np
import torch

MAX_CANDIDATES = 64
MAX_ACTOR_PARAMETERS = 500_000


def centered_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not 2 <= len(values) <= MAX_CANDIDATES or not np.isfinite(values).all():
        raise ValueError('Need 2..64 finite fitness values')
    order = np.argsort(values, kind='stable')
    ranked = np.empty_like(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranked[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranked / (len(values) - 1) - .5


def noise(seed, dimension):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**63:
        raise ValueError('Need a nonnegative 63-bit integer seed')
    if isinstance(dimension, bool) or not isinstance(dimension, int) or not 1 <= dimension <= MAX_ACTOR_PARAMETERS:
        raise ValueError('Actor dimension exceeds the bounded search limit')
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    return torch.randn(dimension, generator=generator, dtype=torch.float32)


def mirrored_gradient(seeds, plus, minus, dimension, sigma):
    """Gradient in normalized parameter coordinates, with tied centered ranks.

    Store seeds and scalar fitness only. Regenerate one direction at a time;
    never allocate a dimension-squared covariance or a shared noise table.
    """
    seeds = list(seeds)
    if not 1 <= len(seeds) <= MAX_CANDIDATES // 2 or len(set(seeds)) != len(seeds):
        raise ValueError('Need 1..32 distinct mirrored direction seeds')
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('Need a positive finite noise standard deviation')
    plus, minus = np.asarray(plus, dtype=np.float64), np.asarray(minus, dtype=np.float64)
    if plus.shape != (len(seeds),) or minus.shape != plus.shape:
        raise ValueError('Each direction needs exactly one plus and minus fitness')
    ranks = centered_ranks(np.concatenate((plus, minus)))
    gradient = torch.zeros_like(noise(seeds[0], dimension))
    for seed, weight in zip(seeds, ranks[:len(seeds)] - ranks[len(seeds):]):
        gradient.add_(noise(seed, dimension), alpha=float(weight))
    gradient.div_(2 * len(seeds) * sigma)
    if not torch.isfinite(gradient).all():
        raise ValueError('Nonfinite parameter-search gradient')
    return gradient


def actor_layout(model):
    expected = ('linear.1.weight', 'linear.1.bias', 'linear.4.weight',
                'linear.4.bias', 'final.weight', 'final.bias')
    parameters = dict(model.named_parameters())
    actor_names = tuple(name for name in parameters if not name.startswith('value_head.'))
    if actor_names != expected:
        raise ValueError('Search screening supports only the shared ReLU MLP without LayerNorm')
    layout = [(name, tuple(parameters[name].shape), parameters[name].numel()) for name in expected]
    if sum(size for _, _, size in layout) > MAX_ACTOR_PARAMETERS:
        raise ValueError('Actor exceeds the bounded parameter limit')
    if any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in parameters.values()):
        raise ValueError('Search screening requires float32 CPU weights')
    return layout


@torch.no_grad()
def pack_actor(model):
    parameters = dict(model.named_parameters())
    return torch.cat([parameters[name].detach().reshape(-1) for name, _, _ in actor_layout(model)])


@torch.no_grad()
def install_actor(model, vector):
    layout = actor_layout(model)
    if vector.shape != (sum(size for _, _, size in layout),) or vector.dtype != torch.float32 or vector.device.type != 'cpu':
        raise ValueError('Malformed actor vector')
    if not torch.isfinite(vector).all():
        raise ValueError('Nonfinite actor vector')
    parameters = dict(model.named_parameters())
    offset = 0
    for name, shape, size in layout:
        parameters[name].copy_(vector[offset:offset + size].view(shape))
        offset += size


class PreparedPopulationActor:
    """Validate and own contiguous candidate weights once, outside the frame loop."""

    @torch.no_grad()
    def __init__(self, model, vectors):
        layout = actor_layout(model)
        dimension = sum(size for _, _, size in layout)
        if vectors.ndim != 2 or not 1 <= vectors.shape[0] <= MAX_CANDIDATES or vectors.shape[1] != dimension:
            raise ValueError('Population must contain 1..64 bounded actor vectors')
        if vectors.device.type != 'cpu' or vectors.dtype != torch.float32:
            raise ValueError('Screening requires float32 CPU arrays')
        if not torch.isfinite(vectors).all():
            raise ValueError('Nonfinite actor population')
        self.population = vectors.shape[0]
        self.input_dim = layout[0][1][1]
        self.fields = []
        offset = 0
        for _, shape, size in layout:
            # Own a contiguous copy: later caller mutations cannot change this
            # validated population, including the single-candidate case.
            field = vectors[:, offset:offset + size].view(self.population, *shape)
            self.fields.append(field.detach().clone(memory_format=torch.contiguous_format))
            offset += size

    @torch.no_grad()
    def __call__(self, observations):
        if observations.shape != (self.population, self.input_dim):
            raise ValueError('Need one observation per population member')
        if observations.device.type != 'cpu' or observations.dtype != torch.float32:
            raise ValueError('Screening requires float32 CPU observations')
        if not torch.isfinite(observations).all():
            raise ValueError('Nonfinite observations')
        values = observations
        for index in (0, 2, 4):
            values = torch.bmm(self.fields[index], values.unsqueeze(-1)).squeeze(-1) + self.fields[index + 1]
            if index != 4:
                values = torch.relu(values)
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite screening logits')
        return values


def population_logits(model, vectors, observations):
    """Convenience for a single numerical check, not a per-frame constructor."""
    return PreparedPopulationActor(model, vectors)(observations)
