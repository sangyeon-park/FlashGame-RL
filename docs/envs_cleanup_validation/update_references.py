"""Update active callers only; recorded/frozen sources are intentionally untouched."""
from pathlib import Path
import json
import re

ROOT=Path(__file__).resolve().parents[2]
MODULES={
    'envs.base':'envs.interfaces', 'envs.tensor':'envs.adapters',
    'envs.gymnasium':'envs.adapters', 'envs.builtins':'envs.registry',
    'envs.walk_the_stork':'envs.walk_the_stork.env',
    'envs.struggling':'envs.struggling.env', 'envs.qwop':'envs.qwop.env',
    'envs.qwop_backends.chrome':'envs.qwop.backends',
    'envs.qwop_backends.embedded':'envs.qwop.backends',
    'envs.qwop_backends.multiprocess':'envs.qwop.backends',
    'envs.tasks.value_bounds':'envs.qwop.reward',
    'envs.tasks.qwop.source':'games.qwop.runtimes',
    'envs.tasks.walk_the_stork':'envs.walk_the_stork',
    'envs.tasks.struggling':'envs.struggling', 'envs.tasks.qwop':'envs.qwop',
}
for game in ('walk_the_stork','struggling','qwop'):
    for sub in ('state','reward'):
        MODULES[f'envs.tasks.{game}.{sub}']=f'envs.{game}.{sub}'
HELPERS={
    'bounded_progress': {'bounded_distance':'bounded_distance','frame_reward':'bounded_frame_reward','episode_return':'bounded_episode_return'},
    'completion_distance': {'episode_target':'completion_distance_episode_target','frame_reward':'completion_distance_frame_reward'},
    'completion_priority': {'bounded_distance':'priority_distance','frame_reward':'priority_frame_reward','episode_return':'priority_episode_return'},
    'landing_dense': {'bounded_distance':'landing_distance','finish_potential':'landing_finish_potential','frame_reward':'landing_frame_reward','episode_return':'landing_episode_return'},
    'curriculum': {'mixed_frame_reward':'curriculum_frame_reward'}, 'repeat':{},
}
for name in HELPERS: MODULES['envs.tasks.qwop_'+name]='envs.qwop.tasks'

def replace_import(match):
    indent, module, symbols=match.groups()
    if module.startswith('envs.tasks.qwop_'):
        helpers=HELPERS[module.removeprefix('envs.tasks.qwop_')]
        reward_symbols=[];task_symbols=[]
        for item in symbols.split(','):
            original=item.strip();parts=original.split(' as ');name=parts[0]
            if name in helpers:reward_symbols.append(helpers[name]+' as '+(parts[1] if len(parts)>1 else name))
            else:task_symbols.append(original)
        result=[]
        if reward_symbols:result.append(indent+'from envs.qwop.reward import '+', '.join(reward_symbols))
        if task_symbols:result.append(indent+'from envs.qwop.tasks import '+', '.join(task_symbols))
        return '\n'.join(result)
    if module=='envs.qwop' and 'VectorQWOPReferenceEnv' in symbols:
        others=[x.strip() for x in symbols.split(',') if x.strip()!='VectorQWOPReferenceEnv']
        return (indent+'from envs.qwop.backends import VectorQWOPReferenceEnv'+
                ('\n'+indent+'from envs.qwop.env import '+', '.join(others) if others else ''))
    return indent+'from '+MODULES.get(module,module)+' import '+symbols

PATHS={
    'envs/tasks/README.md':'envs/README.md',
    'envs/tasks/':'envs/',
    'envs/resources/qwop_adapter.js':'games/qwop/runtimes/adapter.js',
    'envs/resources/qwop_engine.cjs':'games/qwop/runtimes/engine.cjs',
    'envs/resources/qwop_reward.js':'envs/qwop/reward.js',
    'envs/walk_the_stork.py':'envs/walk_the_stork/env.py',
    'envs/struggling.py':'envs/struggling/env.py',
    'envs/qwop.py':'envs/qwop/env.py',
}
def main():
    paths=[]
    for folder in ('envs','flashgame_rl','configs','games','runtime','models','algorithms','training','tests','experiments','examples','tools/benchmark'):
        paths.extend((ROOT/folder).rglob('*.py'))
    paths.extend([ROOT/'tools/verify_migration_baseline.py'])
    for p in paths:
        original=p.read_text(encoding='utf-8');text=original
        text=re.sub(r'(?m)^([ \t]*)from (envs\.[\w.]+) import ([^\n]+)$',replace_import,text)
        # Quoted module paths used by patches, metadata and dynamic loaders.
        text=re.sub(r"(['\"])(envs\.[\w.]+)(?=['\"])",lambda m:m[1]+MODULES.get(m[2],m[2]),text)
        text=text.replace("'envs.tasks.'","'envs.'")
        for a,b in PATHS.items():text=text.replace(a,b)
        if text!=original:p.write_text(text,encoding='utf-8')
    for name in ('module_map','resource_map'):
        p=ROOT/f'runtime/{name}.json';data=json.loads(p.read_text(encoding='utf-8'))
        for key,value in data.items():
            value=MODULES.get(value,value)
            for a,b in PATHS.items():value=value.replace(a,b)
            data[key]=value
        p.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    # Node code has filesystem imports, not Python module names.
    p=ROOT/'games/qwop/runtimes/engine.cjs';text=p.read_text(encoding='utf-8')
    text=text.replace("path.join(__dirname, '..', '..', 'games', 'qwop', 'assets')","path.join(__dirname, '..', 'assets')")
    text=text.replace("'../tasks/qwop/","'../../../envs/qwop/")
    p.write_text(text,encoding='utf-8')
    p=ROOT/'tests/test_qwop_engine.cjs'
    p.write_text(p.read_text(encoding='utf-8').replace('../envs/resources/qwop_engine.cjs','../games/qwop/runtimes/engine.cjs'),encoding='utf-8')
    for p in [ROOT/'README.md',* (ROOT/'docs').glob('*.md'),*(ROOT/'docs/mdp').glob('*.md')]:
        text=p.read_text(encoding='utf-8')
        for a,b in PATHS.items():text=text.replace(a,b)
        text=text.replace('envs.base.StepBatch','envs.interfaces.StepBatch').replace('from envs.base import','from envs.interfaces import')
        p.write_text(text,encoding='utf-8')
    p=ROOT/'pyproject.toml';text=p.read_text(encoding='utf-8')
    text=text.replace('envs = ["resources/*.js", "resources/*.cjs", "tasks/qwop/*.js"]','"envs.qwop" = ["*.js"]')
    text=text.replace('"games.qwop.runtimes" = ["*.js"]','"games.qwop.runtimes" = ["*.js", "*.cjs"]')
    p.write_text(text,encoding='utf-8')

if __name__=='__main__':main()
