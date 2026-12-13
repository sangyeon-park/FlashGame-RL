"""Checkout-relative resources shared by editable installs and frozen run sources.

The small legacy mapping supports old checkpoint metadata without importing RL.
No training or Torch dependency belongs in this module (physics children use it).
"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / 'runs'
MODULE_MAP = json.loads((Path(__file__).parent/'module_map.json').read_text(encoding='utf-8'))
RESOURCE_MAP = json.loads((Path(__file__).parent/'resource_map.json').read_text(encoding='utf-8'))


def node_executable():
    """Node.js from FLASHGAME_NODE or PATH, or None; the single lookup shared by runtimes, tools and tests."""
    import os, shutil
    return os.environ.get('FLASHGAME_NODE') or shutil.which('node')


def resource_path(relative):
    relative = str(relative).replace('\\','/').strip('/')
    if relative=='RL/RL':relative='RL'
    while relative.startswith('RL/RL/'):relative=relative[3:]
    for shared in ('measurements','emulator','autopilot_scripts','images','screenshots'):
        if relative=='RL/'+shared or relative.startswith('RL/'+shared+'/'):
            relative=relative[3:]
    if relative in RESOURCE_MAP:
        return PROJECT_ROOT/RESOURCE_MAP[relative]
    if relative.startswith('RL/') and relative.endswith('.py'):
        module=relative[3:-3]
        if module in MODULE_MAP:
            return PROJECT_ROOT/(MODULE_MAP[module].replace('.','/')+'.py')
    for old,new in (
        ('RL/results','runs'), ('RL/assets/qwop','games/qwop/html/assets'),
        ('RL/assets/struggling','games/struggling/assets/struggling'),
        ('RL/reference','third_party'), ('autopilot_scripts','games/walk_the_stork/assets/autopilot_scripts'),
    ):
        if relative==old or relative.startswith(old+'/') or old=='RL/assets/struggling' and relative.startswith(old):
            return PROJECT_ROOT/(new+relative[len(old):])
    if relative.startswith('RL/') and relative.endswith('_env.json'):
        return PROJECT_ROOT/'configs/games'/Path(relative).name
    if relative=='emulator/bird.swf':return PROJECT_ROOT/'games/walk_the_stork/assets/bird.swf'
    if relative=='emulator/struggling.swf':return PROJECT_ROOT/'games/struggling/assets/struggling.swf'
    if relative.startswith('emulator/'):
        archived=PROJECT_ROOT/'archive/legacy'/relative
        return archived if archived.exists() else PROJECT_ROOT/relative
    return PROJECT_ROOT/relative
