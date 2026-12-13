"""One-time, manifest-backed FlashGame-RL migration. Never touches run snapshots.

prepare: preserve original sources and hashes before making any changes.
scaffold: relocate active modules with explicit imports and resource locations.
finalize: move original sources/results after the new implementation is verified.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'docs/migration/manifest.json'
ARCHIVE = ROOT / 'archive/legacy'
MAP = {
    'config': 'configs.schema', 'model': 'models.mlp', 'ppo_model': 'models.heads',
    'agent': 'algorithms.pqn', 'ppo_agent': 'algorithms.ppo', 'sac': 'algorithms.sac',
    'fast_offpolicy': 'algorithms.off_policy', 'flash_layers': 'models.flash_layers',
    'flash_distribution': 'models.flash_distribution',
    'env': 'envs.walk_the_stork', 'physics': 'games.walk_the_stork.simulator.physics',
    'struggling': 'envs.struggling', 'struggling_score': 'games.struggling.simulator.score',
    'qwop': 'envs.qwop.html', 'qwop_source': 'games.qwop.html.simulator.source',
    'qwop_chrome': 'envs.qwop_backends.chrome', 'qwop_fast': 'envs.qwop_backends.embedded',
    'qwop_chrome_runtime': 'games.qwop.html.runtimes.chrome',
    'qwop_multiprocess': 'envs.qwop_backends.multiprocess',
    'qwop_process_runner': 'games.qwop.html.runtimes.process',
    'optimizers': 'training.optimizers', 'plasticity': 'training.metrics',
    'sigreg': 'training.regularization', 'tensorboard_logging': 'training.logging',
    'training_summary': 'training.summary', 'ppo_diagnostics': 'training.diagnostics',
    'ppo_complete_episodes': 'training.trainers.complete_episodes',
    'train_pqn': 'training.trainers.on_policy', 'train': 'training.train',
    'evaluate_checkpoint': 'training.evaluate',
    'qwop_repeat': 'envs.tasks.qwop_repeat',
    'qwop_completion_distance': 'envs.tasks.qwop_completion_distance',
    'qwop_completion_priority': 'envs.tasks.qwop_completion_priority',
    'qwop_bounded_progress': 'envs.tasks.qwop_bounded_progress',
    'qwop_landing_dense': 'envs.tasks.qwop_landing_dense',
    'resource_audit': 'runtime.audit', 'git_query_guard': 'runtime.git_guard',
    'qwop_ablation': 'experiments.qwop.html.ablation', 'qwop_pqn_study': 'experiments.qwop.html.pqn',
    'qwop_sac': 'training.trainers.sac', 'qwop_fast_offpolicy': 'training.trainers.off_policy',
    'qwop_study_launch': 'runtime.study', 'qwop_sequential_queue': 'experiments.qwop.html.queue',
    'qwop_search_core': 'experiments.qwop.html.search_core',
    'qwop_parameter_search': 'experiments.qwop.html.parameter_search',
    'qwop_population_eval': 'experiments.qwop.html.population_eval',
    'qwop_transfer': 'experiments.qwop.html.transfer',
    'qwop_campaign_report': 'experiments.qwop.html.report',
    'qwop_policy_divergence': 'experiments.qwop.html.policy_divergence',
    'qwop_td3_diagnostic': 'experiments.qwop.html.td3_diagnostic',
}
for name in ('benchmark_devices', 'benchmark_pqn', 'benchmark_struggling', 'analyze_game_timing',
             'play_game', 'verify_game', 'probe_struggling', 'verify_struggling', 'replay_struggling',
             'report_struggling', 'extract_struggling_score', 'audit_qwop_best_browser', 'fetch_qwop',
             'plot_results', 'migrate_results', 'migrate_tensorboard'):
    MAP[name] = 'tools.benchmark.' + name
JS_MAP = {
    'qwop_fast.js': 'envs/resources/qwop_adapter.js',
    'qwop_reward.js': 'envs/resources/qwop_reward.js',
    'qwop_engine.cjs': 'envs/resources/qwop_engine.cjs',
    'qwop_worker.js': 'games/qwop/html/runtimes/worker.js',
    'qwop_worker_pool.js': 'games/qwop/html/runtimes/worker_pool.js',
    'qwop_scheduled_entry.ps1': 'runtime/qwop_scheduled_entry.ps1',
    'pqn_bridge.as': 'games/walk_the_stork/assets/pqn_bridge.as',
}


def checked(path):
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT) or resolved == ROOT:
        raise ValueError(f'Unsafe migration path: {resolved}')
    return path


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, text):
    path = checked(ROOT / path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')


def prepare():
    if MANIFEST.exists():
        raise RuntimeError('Migration manifest already exists; do not overwrite the original baseline')
    originals = [p for p in ROOT.iterdir() if p.is_file()]
    originals += [p for p in (ROOT/'RL').iterdir() if p.is_file()]
    originals += [p for p in (ROOT/'tmp').glob('*.py')]
    records = []
    for path in originals:
        relative = path.relative_to(ROOT)
        target = ARCHIVE / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        records.append(dict(source=relative.as_posix(), archive=target.relative_to(ROOT).as_posix(),
                            bytes=path.stat().st_size, sha256=sha(path)))
    results = []
    for path in sorted((ROOT/'RL/results').rglob('*')):
        if path.is_file():
            results.append(dict(source=path.relative_to(ROOT).as_posix(),
                                target='runs/'+path.relative_to(ROOT/'RL/results').as_posix(),
                                bytes=path.stat().st_size, sha256=sha(path)))
    old_inventory = json.loads((ROOT/'docs/architecture/file_inventory.json').read_text(encoding='utf-8'))
    preserved = [dict(path=r['path'], bytes=r['bytes'], modified_ns=r['modified_ns'])
                 for r in old_inventory['files'] if r['path'].startswith('measurements/')]
    plan = dict(created=datetime.now(timezone.utc).isoformat(), root=str(ROOT), phase='prepared',
                originals=records, runs=results, preserved_measurements=preserved,
                module_map=MAP, resource_map=JS_MAP)
    write('docs/migration/manifest.json', json.dumps(plan, ensure_ascii=False, indent=2))
    print(f'Preserved {len(records)} original files; hashed {len(results)} result files')


def transformed(source, name):
    """Rewrite imports/resources without executing code or editing originals."""
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1]+len(line))
    def pos(line, column):
        # AST column offsets are UTF-8 byte offsets, not Unicode character offsets.
        return offsets[line-1]+len(lines[line-1].encode('utf-8')[:column].decode('utf-8'))
    changes = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ''
            if node.level or module.startswith('RL.') or module == 'RL':
                local = module.removeprefix('RL.')
                if module == 'RL' or not local:
                    replacement = '\n'.join('import '+MAP[a.name]+' as '+(a.asname or a.name)
                                             for a in node.names if a.name in MAP)
                    if len(replacement.splitlines()) != len(node.names):
                        raise ValueError((name, ast.get_source_segment(source,node)))
                else:
                    replacement = 'from '+MAP.get(local, 'tests.'+local)+' import '+', '.join(
                        a.name+(' as '+a.asname if a.asname else '') for a in node.names)
                changes.append((pos(node.lineno,node.col_offset),pos(node.end_lineno,node.end_col_offset),replacement))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and isinstance(node.right, ast.Constant) and isinstance(node.right.value,str):
            if isinstance(node.left,ast.Name) and node.left.id in ('ROOT','PROJECT'):
                prefix = '' if node.left.id == 'PROJECT' else 'RL/'
                literal = prefix + node.right.value
                changes.append((pos(node.lineno,node.col_offset),pos(node.end_lineno,node.end_col_offset),
                                f'resource_path({literal!r})'))
    for start,end,value in sorted(changes,reverse=True):
        source = source[:start]+value+source[end:]
    # Patch-target and subprocess module strings also use the new namespaces.
    for original,target in sorted(MAP.items(),key=lambda x:-len(x[0])):
        source = re.sub(r'\bRL\.'+re.escape(original)+r'\b',target,source)
    source = source.replace("Path(__file__).resolve().parent.parent", 'PROJECT_ROOT')
    source = source.replace("Path(__file__).resolve().parents[1]", 'PROJECT_ROOT')
    source = source.replace("Path(__file__).resolve().parent", 'PROJECT_ROOT')
    source = source.replace('PROJECT=ROOT.parent', 'PROJECT=PROJECT_ROOT')
    source = source.replace('cwd=ROOT.parent', 'cwd=PROJECT_ROOT')
    # All rewritten resource paths are rooted at the current checkout or frozen copy.
    parsed=ast.parse(source)
    after=0
    for n in parsed.body:
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str) or isinstance(n,ast.ImportFrom) and n.module=='__future__':
            after=n.end_lineno
        else:break
    lines=source.splitlines(keepends=True)
    lines.insert(after,'\nfrom runtime.paths import PROJECT_ROOT, resource_path\n')
    return ''.join(lines)


def scaffold():
    plan=json.loads(MANIFEST.read_text(encoding='utf-8'))
    if plan['phase']!='prepared':raise RuntimeError('Scaffold can run only once after prepare; current implementation must not be overwritten')
    originals=ARCHIVE/'RL'
    for path in originals.glob('*.py'):
        name=path.stem
        if name=='__init__':
            continue
        target = 'tests.'+name if name.startswith('test_') else MAP[name]
        source=transformed(path.read_text(encoding='utf-8-sig'), name)
        write(target.replace('.','/')+'.py', source)
    for filename,target in JS_MAP.items():
        write(target, (originals/filename).read_text(encoding='utf-8-sig'))
    for path in (ROOT/'RL/assets/qwop').iterdir():
        dest=ROOT/'games/qwop/html/assets'/path.name
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    for filename in ('struggling.json','struggling_score.json'):
        dest=ROOT/'games/struggling/assets'/filename
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'RL/assets'/filename,dest)
    for game,filename in [('walk_the_stork','bird.swf'),('struggling','struggling.swf')]:
        dest=ROOT/'games'/game/'assets'/filename
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'emulator'/filename,dest)
    shutil.copytree(ROOT/'autopilot_scripts',ROOT/'games/walk_the_stork/assets/autopilot_scripts',dirs_exist_ok=True)
    shutil.copytree(ROOT/'RL/reference',ROOT/'third_party',dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for path in originals.glob('*.json'):
        write('configs/games/'+path.name,path.read_text(encoding='utf-8-sig'))
    for path in originals.glob('*.md'):
        write('docs/legacy_rl/'+path.name,path.read_text(encoding='utf-8-sig'))
    write('configs/requirements-kron.txt',(originals/'requirements-kron.txt').read_text())
    for folder in ('flashgame_rl','games','envs','models','algorithms','training','runtime','configs','experiments','tests','tools/benchmark',
                   'envs/tasks','envs/qwop_backends','algorithms/buffers','training/trainers','experiments/qwop/html',
                   'games/walk_the_stork/simulator','games/struggling/simulator','games/qwop/html/simulator','games/qwop/html/runtimes'):
        directory=ROOT/folder
        directory.mkdir(parents=True,exist_ok=True)
        for p in [directory,*list(directory.parents)]:
            if p==ROOT:break
            if not (p/'__init__.py').exists():write((p/'__init__.py').relative_to(ROOT), '"""FlashGame-RL package."""\n')
    plan['phase']='scaffolded'
    write('docs/migration/manifest.json',json.dumps(plan,ensure_ascii=False,indent=2))
    print('Created active packages; original files remain available for comparison')


def finalize():
    plan=json.loads(MANIFEST.read_text(encoding='utf-8'))
    if plan['phase']=='finalized':raise RuntimeError('Already finalized')
    source=checked(ROOT/'RL/results');dest=checked(ROOT/'runs')
    if dest.exists():raise RuntimeError('runs already exists; cannot overwrite results')
    for row in plan['runs']:
        if sha(ROOT/row['source'])!=row['sha256']:raise RuntimeError('Result changed: '+row['source'])
    source.rename(dest)
    os.symlink(dest,source,target_is_directory=True) if os.name!='nt' else None
    if os.name=='nt':
        # PowerShell New-Item creates a junction without administrator privileges.
        import subprocess
        subprocess.run(['powershell.exe','-NoProfile','-Command',
                        "New-Item -ItemType Junction -Path '"+str(source)+"' -Target '"+str(dest)+"' | Out-Null"],check=True)
    for row in plan['originals']:
        source=checked(ROOT/row['source']);target=checked(ROOT/row['archive'])
        if source.name in ('.gitignore','.gitattributes','README.md') and source.parent==ROOT:
            continue
        if sha(source)!=row['sha256']:raise RuntimeError('Original changed: '+row['source'])
        os.replace(source,target)
    for name in ('emulator','autopilot_scripts','images','screenshots','result_csv'):
        source=checked(ROOT/name);target=checked(ARCHIVE/name)
        if target.exists():raise RuntimeError('Archive target collision: '+name)
        source.rename(target)
    for name in ('assets','reference'):
        source=checked(ROOT/'RL'/name);target=checked(ARCHIVE/'RL'/name)
        if target.exists():raise RuntimeError('Archive target collision: '+name)
        source.rename(target)
    plan['phase']='finalized'
    write('docs/migration/manifest.json',json.dumps(plan,ensure_ascii=False,indent=2))
    print('Archived original code and moved results; legacy result junction installed')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('prepare','scaffold','finalize'))
    globals()[parser.parse_args().phase]()
