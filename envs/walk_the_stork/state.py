"""EDIT HERE: the state vector presented to the policy.

FEATURES controls order/inclusion. To add a feature, add its computation to
values in encode(), then its name to FEATURES. spaces/model dimensions follow
automatically. Physical b/v/q remain in games/walk_the_stork/simulator/physics.py.
"""

# === 1. Physical reset state (order is the simulator's b, v, q contract) ===
PHYSICAL_FIELDS = ('b', 'v', 'q')
INITIAL_STATE = (0., 1., 1.)

# === 2. Policy input: edit names/order here ===
FEATURES = ('(b+180)/360', 'v/divisor', 'q/divisor')

def observation_dim():
    return len(FEATURES)

# === 3. Feature calculations / normalization ===
def encode(state, divisor=100.):
    import torch
    b, v, q = state.unbind(dim=-1)
    values = {
        '(b+180)/360': (b+180.)/360.,
        'v/divisor': v/divisor,
        'q/divisor': q/divisor,
    }
    return torch.stack(tuple(values[name] for name in FEATURES), dim=-1).float()
