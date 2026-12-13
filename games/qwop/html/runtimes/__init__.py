"""Load the task's native state/reward code into every JS runtime (no Torch)."""
from runtime.paths import resource_path

def adapter_source():
    here = resource_path('envs/qwop/html')
    return '\n'.join((here/name).read_text(encoding='utf-8') for name in ('native_state.js','reward.js'))+'\n'+resource_path('RL/qwop_fast.js').read_text(encoding='utf-8')+'\nvoid 0;'
