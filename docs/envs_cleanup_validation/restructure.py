"""One-time, guarded environment layout consolidation; preserves input sources."""
from pathlib import Path
import ast
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
REPORT = Path(__file__).parent

def read(path): return (ROOT/path).read_text(encoding='utf-8')
def write(path, text):
    target = ROOT/path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding='utf-8')

def body(text):
    lines = text.splitlines(keepends=True)
    nodes = ast.parse(text).body
    return '\n'.join(''.join(lines[n.lineno-1:n.end_lineno]) for n in nodes
                     if not isinstance(n, (ast.Import, ast.ImportFrom))
                     and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)))

def imports(texts):
    result = []
    for text in texts:
        lines = text.splitlines()
        for n in ast.parse(text).body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                value = '\n'.join(lines[n.lineno-1:n.end_lineno])
                if value.startswith('from envs.qwop_backends.'): continue
                if value not in result: result.append(value)
    return '\n'.join(result)

def main():
    if (REPORT/'manifest.json').exists(): raise SystemExit('Already consolidated; refusing to overwrite sources')
    originals = {str(p.relative_to(ROOT)).replace('\\','/'):p.read_bytes()
                 for p in (ROOT/'envs').rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    for name, data in originals.items():
        dest = REPORT/'source_before'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    destinations = {}
    def move(old, new):
        write(new, read(old)); destinations[old] = new

    for game in ('walk_the_stork','struggling','qwop'):
        move(f'envs/{game}.py',f'envs/{game}/env.py')
        for name in ('__init__.py','state.py','reward.py'):
            move(f'envs/tasks/{game}/{name}',f'envs/{game}/{name}')
    move('envs/tasks/README.md','envs/README.md')
    for name in ('native_state.js','reward.js'):
        move('envs/tasks/qwop/'+name,'envs/qwop/'+name)

    # One dependency-light public contract replaces base + interfaces.
    contract = read('envs/interfaces.py').replace('from typing import TYPE_CHECKING, Any','from typing import TYPE_CHECKING, Any')
    contract = contract.replace('    from envs.base import StepBatch','    import torch')
    batch = body(read('envs/base.py')).replace('        zeros = torch.zeros_like(rewards)','        import torch\n        zeros = torch.zeros_like(rewards)')
    write('envs/interfaces.py','from __future__ import annotations\n'+contract+'\n\n'+batch+'\n')
    destinations['envs/base.py']='envs/interfaces.py'

    # Shared API adaptation belongs in one file, distinct from game factories.
    tensor, gym = read('envs/tensor.py'), read('envs/gymnasium.py')
    write('envs/adapters.py','"""Shared tensor, scalar and vector adapters; one backend per game."""\n'+imports([tensor,gym])+'\n\n# === Tensor batch API ===\n'+body(tensor)+'\n\n# === NumPy / Gymnasium APIs ===\n'+body(gym)+'\n')
    destinations['envs/tensor.py']=destinations['envs/gymnasium.py']='envs/adapters.py'

    builtins, registry = read('envs/builtins.py'), read('envs/registry.py')
    registry = registry.replace('from envs.builtins import BuiltinGame\n','')
    write('envs/registry.py','"""Lazy game registration, configuration and builtin factories."""\n'+imports([builtins,registry])+'\n\n# === Builtin factory and batch bridge ===\n'+body(builtins)+'\n\n# === Public registration and creation ===\n'+body(registry)+'\n')
    destinations['envs/builtins.py']='envs/registry.py'

    # Preserve native runtime implementations, consolidate their batch adapters.
    native = read('envs/qwop.py')
    reference = next(n for n in ast.parse(native).body if isinstance(n,ast.ClassDef) and n.name=='VectorQWOPReferenceEnv')
    lines=native.splitlines(keepends=True)
    reference_source=''.join(lines[reference.lineno-1:reference.end_lineno])
    write('envs/qwop/env.py', ''.join(lines[:reference.lineno-1]+lines[reference.end_lineno:]))
    names = ['envs/qwop_backends/chrome.py','envs/qwop_backends/embedded.py','envs/qwop_backends/multiprocess.py']
    texts=[read(n) for n in names]
    # ROOT agrees across old modules; imports are deduplicated, class order is stable.
    backend='"""QWOP native batch adapters: Chrome, embedded V8, process pool, Node.\n\nPhysics runtime ownership stays in games.qwop.runtimes. Optional runtimes\ninitialize only when the selected backend is constructed.\n"""\n'+imports([*texts,native])+'\nOBSERVATION_DIM = 288\n'
    for name,text in zip(names,texts):
        backend+='\n# === '+Path(name).stem.upper()+' ===\n'+body(text)+'\n'
        destinations[name]='envs/qwop/backends.py'
    backend+='\n# === NODE REFERENCE ===\n'+reference_source+'\n'
    write('envs/qwop/backends.py',backend)

    # No reward aliases in wrapper modules: every task calls the editable module.
    tasks='"""QWOP task episode bookkeeping and repetition; formulas are in reward.py."""\nfrom dataclasses import replace\nfrom collections import deque\nimport torch\nfrom envs.qwop import reward\n'
    variants = {
        'bounded_progress': {'bounded_distance':'reward.bounded_distance','frame_reward':'reward.bounded_frame_reward','NORMALIZER':'reward.BOUNDED_NORMALIZER'},
        'completion_distance': {'frame_reward':'reward.completion_distance_frame_reward'},
        'completion_priority': {'bounded_distance':'reward.priority_distance','frame_reward':'reward.priority_frame_reward','NORMALIZER':'reward.PRIORITY_NORMALIZER'},
        'landing_dense': {'bounded_distance':'reward.landing_distance','frame_reward':'reward.landing_frame_reward','NORMALIZER':'reward.LANDING_NORMALIZER'},
        'curriculum': {'mixed_frame_reward':'reward.curriculum_frame_reward'},
        'repeat': {},
    }
    import re
    for name, replacements in variants.items():
        old='envs/tasks/qwop_'+name+'.py'
        code=body(read(old))
        for a,b in replacements.items(): code=re.sub(r'\b'+a+r'\b',b,code)
        tasks+='\n# === '+name.upper()+' ===\n'+code+'\n'
        destinations[old]='envs/qwop/tasks.py'
    write('envs/qwop/tasks.py',tasks)
    bounds = read('envs/tasks/value_bounds.py').replace('from dataclasses import dataclass\n','').replace('import torch\n','').replace('from torch import nn\n','')
    write('envs/qwop/reward.py',read('envs/qwop/reward.py')+'\n\n# === Legacy checkpoint value bounds ===\nfrom dataclasses import dataclass\nfrom torch import nn\n'+bounds)
    destinations['envs/tasks/value_bounds.py']='envs/qwop/reward.py'

    move('envs/resources/qwop_adapter.js','games/qwop/runtimes/adapter.js')
    move('envs/resources/qwop_engine.cjs','games/qwop/runtimes/engine.cjs')
    # Drop redundant forwarding JS; canonical native reward has all callers.
    destinations['envs/resources/qwop_reward.js']='envs/qwop/reward.js'
    source=read('envs/tasks/qwop/source.py').replace("here = Path(__file__).parent","here = resource_path('envs/qwop')")
    write('games/qwop/runtimes/__init__.py',source)
    destinations['envs/tasks/qwop/source.py']='games/qwop/runtimes/__init__.py'
    destinations['envs/tasks/__init__.py']='envs/__init__.py'
    destinations['envs/qwop_backends/__init__.py']='envs/qwop/__init__.py'

    # Remove only recorded originals that have replacement content, never runs.
    for old in destinations:
        path=(ROOT/old).resolve()
        assert path.is_relative_to((ROOT/'envs').resolve()), path
        path.unlink()
    old_directories=[ROOT/'envs/tasks',ROOT/'envs/qwop_backends',ROOT/'envs/resources']
    for path in old_directories:
        assert path.resolve().is_relative_to((ROOT/'envs').resolve())
        # Only generated bytecode and now-empty containers can remain here.
        assert all('__pycache__' in p.parts for p in path.rglob('*') if p.is_file()), path
        shutil.rmtree(path)
    # Stale same-name module bytecode obscures package layout; remove generated caches.
    cache=ROOT/'envs/__pycache__'
    if cache.exists():
        assert cache.resolve().is_relative_to((ROOT/'envs').resolve())
        shutil.rmtree(cache)
    manifest=[dict(old_path=name,new_path=destinations.get(name,name),bytes=len(data),sha256=hashlib.sha256(data).hexdigest()) for name,data in originals.items()]
    (REPORT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Preserved and reorganized',len(manifest),'source files')

if __name__=='__main__': main()
