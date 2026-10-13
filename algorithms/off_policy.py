"""Shared exports for existing off-policy research runners."""
from configs.off_policy import FastConfig
from algorithms.flashsac import FlashAgent, RewardScale, project_distribution, collect_events
from algorithms.fasttd3 import TD3Agent
from algorithms.buffers.off_policy import FastReplay
from models.registry import build_fast_actor
from models.flash import FlashActor, FlashCritic, normalize_weights
from models.fasttd3 import TD3Actor, key_mask

def build_fast_agent(config,device):
    from algorithms.registry import make_algorithm
    return make_algorithm(config,device,game='qwop')
