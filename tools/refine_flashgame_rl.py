"""Structural extraction for the one-time migration; source originals stay archived."""
import ast
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]


def read(path):return (ROOT/path).read_text(encoding='utf-8')
def write(path,text):
    p=ROOT/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8',newline='\n')
def extract(source,names):
    tree=ast.parse(source);lines=source.splitlines(keepends=True);parts=[]
    for node in tree.body:
        if getattr(node,'name',None) in names:
            first=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])
            parts.append(''.join(lines[first-1:node.end_lineno]))
    return '\n\n'.join(parts)+'\n'
def remove(source,names):
    tree=ast.parse(source);lines=source.splitlines(keepends=True)
    for node in reversed(tree.body):
        if getattr(node,'name',None) in names:
            first=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])
            del lines[first-1:node.end_lineno]
    return ''.join(lines)


def main():
    stork=read('envs/walk_the_stork.py')
    if 'class StepBatch:' not in stork:
        raise RuntimeError('One-time extraction has already run; refusing to overwrite the implementation')
    write('envs/base.py','"""Common Torch transition batch shared by all games."""\nfrom dataclasses import dataclass\nimport torch\n\n'+extract(stork,{'StepBatch'}))
    stork=remove(stork,{'StepBatch'}).replace('from dataclasses import dataclass','from envs.base import StepBatch')
    stork=stork.replace('def step(self, actions):','def step(self, actions, *, autoreset=True):')
    stork=stork.replace('        self.state = torch.where(done[:, None], self.initial_state, following)',
                        '        self._final_state = following\n        if not autoreset:\n            self.state = following\n            self.frames, self.safe_frames, self.returns = frames, safe_frames, returns\n            result.obs = observations(following, self.config.observation_divisor)\n            return result\n        self.state = torch.where(done[:, None], self.initial_state, following)')
    write('envs/walk_the_stork.py',stork)
    # Extract raw Gogunbuntu state/events; reward, observation and autoreset stay in envs.
    sg=read('envs/struggling.py')
    classnode=next(n for n in ast.parse(sg).body if isinstance(n,ast.ClassDef))
    lines=sg.splitlines(keepends=True)
    methods={n.name:''.join(lines[n.lineno-1:n.end_lineno]) for n in classnode.body if isinstance(n,ast.FunctionDef)}
    init=methods['__init__'].replace('def __init__(self, num_envs, config, device="cpu", seed=None, fixed_pattern=None):',
                                    'def __init__(self, num_envs, physics_dtype="float64", device="cpu", seed=None, fixed_pattern=None):')
    init=init.replace('        config.validate()\n','').replace('self.num_envs, self.config = num_envs, config','self.num_envs = num_envs').replace('config.physics_dtype','physics_dtype')
    init=init.replace('        self.reset()','        self._reset(np.ones(self.num_envs, dtype=bool))')
    reset=methods['_reset']
    rawstep=methods['step'].split('        frames = self.frames + 1')[0].replace('def step(self, actions, *, autoreset=True):','def advance(self, actions):')
    rawstep+='        self.frames += 1\n        self.last_dead[:], self.last_success[:] = dead, success\n        return dead, success\n'
    preamble=sg[:sg.index('class VectorStrugglingEnv:')]
    preamble=preamble.replace('from envs.walk_the_stork import StepBatch\n','')
    preamble=preamble.replace('(Path(__file__).parent / "assets/struggling.json")','resource_path("RL/assets/struggling.json")')
    engine=preamble+'class StrugglingSimulator:\n'+init+'\n'+reset+'\n'
    for name in ('_run','_spin','_ground','_fill_queue'):engine+=methods[name]+'\n'
    engine+=rawstep
    write('games/struggling/simulator/engine.py',engine)
    # The normalized observation belongs to the RL task, not game physics.
    start=sg.index('    def step(self, actions, *, autoreset=True):')
    end=sg.index('\n\n\n@torch.no_grad()',start)
    tail=sg[sg.index('        frames = self.frames + 1',start):end]
    tail=tail.replace('        frames = self.frames + 1','        frames = self.frames.copy()')
    tail=tail.replace('final_obs = self.observations() if limit is not None else None',
                      'final_obs = self.observations() if limit is not None or done.any() else None')
    env='"""Gogunbuntu RL observation, reward, episode and reset rules."""\nimport numpy as np\nimport torch\nfrom envs.base import StepBatch\nfrom games.struggling.simulator.engine import StrugglingSimulator, LIMITS, QUEUE_SIZE, OBSERVATION_DIM, ACTION_DIM\n\n'
    env+='class VectorStrugglingEnv(StrugglingSimulator):\n    observation_dim = OBSERVATION_DIM\n    action_dim = ACTION_DIM\n'
    env+='    def __init__(self, num_envs, config, device="cpu", seed=None, fixed_pattern=None):\n        config.validate()\n        self.config=config\n        super().__init__(num_envs, config.physics_dtype, device, seed, fixed_pattern)\n\n'
    env+='    @property\n'+methods['state']+'\n'+methods['reset']+'\n'+methods['observations']+'\n'
    env+='    def step(self, actions, *, autoreset=True):\n        dead, success = self.advance(actions)\n'+tail+'\n'
    env+=sg[end:]
    write('envs/struggling.py',env)
    score=read('games/struggling/simulator/score.py').replace('(Path(__file__).parent/"assets/struggling_score.json")','resource_path("RL/assets/struggling_score.json")')
    write('games/struggling/simulator/score.py',score)
    for p in (ROOT/'envs').rglob('*.py'):
        text=p.read_text().replace('from envs.walk_the_stork import StepBatch','from envs.base import StepBatch')
        p.write_text(text,encoding='utf-8')
    # Typed configs and neural nets no longer belong inside learner implementations.
    sac=read('algorithms/sac.py');fast=read('algorithms/off_policy.py')
    prefix='from dataclasses import dataclass, asdict\nimport math\n\n'
    write('configs/off_policy.py','"""Existing SAC/Flash/TD3 defaults and validated bounds."""\n'+prefix+extract(sac,{'SACConfig'})+'\n'+extract(fast,{'FastConfig'}))
    common='import copy\nimport importlib.util\nimport math\nfrom pathlib import Path\nimport numpy as np\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F\nfrom runtime.paths import resource_path\n'
    write('models/sac.py','"""Existing SAC categorical actor/Q network; initialization preserved."""\n'+common+'from torch.distributions import Categorical\n'+extract(sac,{'SACActor'}))
    write('algorithms/buffers/sac.py','"""Bounded CPU replay for SAC."""\nimport numpy as np\nimport torch\n'+extract(sac,{'Replay'}))
    sac=remove(sac,{'SACConfig','SACActor','Replay'})
    sac+='\nfrom configs.off_policy import SACConfig\nfrom models.sac import SACActor\nfrom algorithms.buffers.sac import Replay\n'
    write('algorithms/sac.py',sac)
    imports=extract(fast,set())
    layers='from models.flash_layers import (FlashSACEmbedder, FlashSACBlock, UnitRMSNorm, UnitLinear, EnsembleFlashSACEmbedder, EnsembleFlashSACBlock, EnsembleUnitRMSNorm, EnsembleUnitLinear)\n'
    write('models/flash.py','"""FlashSAC actor/critic modules with original parameter names."""\n'+common+layers+extract(fast,{'normalize_weights','FlashActor','FlashCritic'}))
    td3model=extract(fast,{'_td3_module','key_mask','TD3Actor'})
    td3model=td3model.replace("Path(__file__).parent/'reference/fast_offpolicy/fasttd3/fast_td3/fast_td3.py'", "resource_path('RL/reference/fast_offpolicy/fasttd3/fast_td3/fast_td3.py')")
    write('models/fasttd3.py','"""Pinned FastTD3 network and native-key action mapping."""\n'+common+td3model)
    write('algorithms/buffers/off_policy.py','"""Bounded native-key/discrete replay."""\n'+common+extract(fast,{'FastReplay'}))
    write('algorithms/flashsac.py','"""FlashSAC discrete update and exploration adaptation."""\n'+common+'from configs.off_policy import FastConfig\nfrom models.flash import FlashActor, FlashCritic, normalize_weights\n'+extract(fast,{'collect_events','project_distribution','RewardScale','FlashAgent'}))
    write('algorithms/fasttd3.py','"""FastTD3 update with four latent signs mapped to native QWOP keys."""\n'+common+'from configs.off_policy import FastConfig\nfrom models.fasttd3 import TD3Actor, _td3_module, key_mask\n'+extract(fast,{'TD3Agent'}))
    actorbuilder=extract(fast,{'build_fast_actor'})
    write('models/registry.py','"""Policy/model loading independent of trainer implementation."""\nfrom models.mlp import MLP\nfrom models.flash import FlashActor\nfrom models.fasttd3 import TD3Actor\n'+actorbuilder+'\n'+extract(read('models/mlp.py'),{'build_model'}))
    registry=read('models/registry.py').replace('from algorithms.off_policy import FastConfig, build_fast_actor','from configs.off_policy import FastConfig').replace('from algorithms.sac import SACActor','from models.sac import SACActor')
    write('models/registry.py',registry)
    write('algorithms/off_policy.py','"""Shared exports for existing off-policy research runners."""\nfrom configs.off_policy import FastConfig\nfrom algorithms.flashsac import FlashAgent, RewardScale, project_distribution, collect_events\nfrom algorithms.fasttd3 import TD3Agent\nfrom algorithms.buffers.off_policy import FastReplay\nfrom models.registry import build_fast_actor\n')
    mlp=remove(read('models/mlp.py'),{'build_model'})
    mlp+='\ndef build_model(config):\n    from models.registry import build_model as builder\n    return builder(config)\n'
    write('models/mlp.py',mlp)
    # Registration/loading is lazy; optional Chrome never starts on import.
    for p in [ROOT/'envs/struggling.py',ROOT/'games/struggling/simulator/engine.py']:
        ast.parse(p.read_text())
    print('Extracted simulator, common batches, typed off-policy configs, neural nets and replay buffers')


if __name__=='__main__':main()
