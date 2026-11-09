"""Combo registry/feature sizes shared with the native detector, plus the v2 design reference.

The training reward is computed in native/combo_events.h. `ComboVarietyReward`
below is the engine-independent specification of the combo_v2 budget formula;
it is not used by the environment and does not model combo_v3, combo_v4 or combo_v5.
"""
# Fixed registry order shared with native/combo_events.h.
COMBO_FAMILIES = ('aas_slam', 'asa_knife', 'aaaasss_juggle', 'aaas_punch_loop',
                  'aaasasa_knife_loop', 'dash_s_air', 'uppercut', 'stomp', 'dash_a_slam')
COMBO_HISTORY = 12
K = len(COMBO_FAMILIES)
COMBO_FEATURES = 2 * K + 3 + COMBO_HISTORY * 7 + K + 1 + 1
COMBO3_FEATURES = K + (K + 1) + K + COMBO_HISTORY * 7 + K + 1 + 1 + 1
COMBO4_FEATURES = COMBO3_FEATURES + K + 1 + K
COMBO5_FEATURES = COMBO3_FEATURES + K
FEATURES = {'base_v1': 0, 'combo_v2': COMBO_FEATURES, 'combo_v3': COMBO3_FEATURES, 'combo_v4': COMBO4_FEATURES,
            'combo_v5': COMBO5_FEATURES}

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ComboRewardConfig:
    episode_budget: float = 3.0
    repeat_decay: float = 0.5

    def __post_init__(self):
        if not math.isfinite(self.episode_budget) or self.episode_budget < 0:
            raise ValueError('episode_budget must be finite and nonnegative')
        if not math.isfinite(self.repeat_decay) or not 0 <= self.repeat_decay < 1:
            raise ValueError('repeat_decay must be in [0, 1)')


class ComboVarietyReward:
    """Each family owns 1/K of the episode reward budget.

    event_id is a strictly increasing completion ID shared by all victims of
    one completion. Families must come from a fixed, versioned registry.
    """
    def __init__(self, families, config=None):
        self.families = tuple(families)
        if not self.families or any(not isinstance(x, str) or not x for x in self.families):
            raise ValueError('families must contain nonempty string identifiers')
        if len(set(self.families)) != len(self.families):
            raise ValueError('family identifiers must be unique')
        self.config = config or ComboRewardConfig()
        self.reset()

    def reset(self):
        self.checkpoint = None
        self.last_event_id = -1
        self.episode_paid = 0.0
        self.counts = dict.fromkeys(self.families, 0)

    def advance(self, checkpoint):
        if type(checkpoint) is not int or checkpoint < 0:
            raise ValueError('checkpoint must be a nonnegative integer')
        if self.checkpoint is None or checkpoint > self.checkpoint:
            self.checkpoint = checkpoint
        # Genuine progress also never replenishes the episode-wide budget.

    def credit(self, *, checkpoint, event_id, family, damage,
               completed=True, player_attributed=True):
        if family not in self.counts:
            raise ValueError('unknown combo family')
        if type(event_id) is not int or event_id < 0:
            raise ValueError('event_id must be a nonnegative integer')
        if not math.isfinite(damage) or damage < 0:
            raise ValueError('damage must be finite and nonnegative')
        if not completed or not player_attributed or damage == 0:
            return 0.0
        if event_id <= self.last_event_id:
            return 0.0
        self.advance(checkpoint)
        if checkpoint < self.checkpoint:
            return 0.0
        self.last_event_id = event_id
        uses = self.counts[family]
        self.counts[family] += 1
        bonus = (self.config.episode_budget / len(self.families)
                 * (1 - self.config.repeat_decay) * self.config.repeat_decay ** uses)
        self.episode_paid += bonus
        return bonus

    def observation(self):
        """Appended features (2*K+3), in immutable registry order.

        Counts/(1+counts), frequencies, total/(1+total), coverage, remaining
        budget. Counts retain magnitude information lost by frequencies alone.
        Not yet appended to the environment's existing 256D observations.
        """
        counts = [self.counts[f] for f in self.families]
        total = sum(counts)
        coverage = sum(n > 0 for n in counts) / len(counts)
        remaining = (max(0.0, 1 - self.episode_paid / self.config.episode_budget)
                     if self.config.episode_budget else 0.0)
        return ([n / (1 + n) for n in counts]
                + [n / total if total else 0.0 for n in counts]
                + [total / (1 + total), coverage, remaining])

    def state(self):
        return dict(version='combo_variety_geometric_v2', families=list(self.families),
                    checkpoint=self.checkpoint, counts=dict(self.counts),
                    episode_paid=self.episode_paid)
