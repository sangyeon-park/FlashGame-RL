"""Verify preserved sources, active imports/docs and clean wheel packaging."""
from pathlib import Path
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[2]
REPORT=Path(__file__).parent

def main():
    manifest=json.loads((REPORT/'manifest.json').read_text(encoding='utf-8'))
    for row in manifest:
        old=REPORT/'source_before'/row['old_path']
        assert old.stat().st_size==row['bytes'],old
        assert hashlib.sha256(old.read_bytes()).hexdigest()==row['sha256'],old
        assert (ROOT/row['new_path']).is_file(),row
    source_dirs=('envs','games','flashgame_rl','runtime','training','models','algorithms','configs','tests','experiments','examples','tools/benchmark')
    obsolete=('envs.tasks','envs.qwop_backends','envs.base','envs.builtins','envs.tensor','envs.gymnasium')
    python_count=0
    for name in source_dirs:
        for path in (ROOT/name).rglob('*.py'):
            text=path.read_text(encoding='utf-8');ast.parse(text,filename=str(path));python_count+=1
            for node in ast.walk(ast.parse(text)):
                if isinstance(node,ast.ImportFrom) and node.module:
                    assert not any(node.module==old or node.module.startswith(old+'.') for old in obsolete),(path,node.module)
    docs=[ROOT/'envs/README.md',ROOT/'README.md',ROOT/'docs/API.md',ROOT/'docs/EXTENDING.md',*(ROOT/'docs/mdp').glob('*.md')]
    links=0
    for path in docs:
        for target in re.findall(r'(?<!!)\[[^\]]+\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if target.startswith(('http:','https:','#','mailto:')):continue
            target=target.split('#')[0].split(':')[0]
            assert (path.parent/target).resolve().exists(),(path,target)
            links+=1
    clean=subprocess.run([sys.executable,'-c',"import sys; import flashgame_rl; assert 'torch' not in sys.modules; assert 'playwright' not in sys.modules; assert 'envs.qwop.backends' not in sys.modules"],cwd=ROOT,capture_output=True,text=True)
    assert clean.returncode==0,clean.stderr
    files=[str(p.relative_to(ROOT)).replace('\\','/') for p in (ROOT/'envs').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    report=dict(preserved_sources=len(manifest),before_files=len(manifest),after_files=len(files),python_parsed=python_count,doc_links=links,lazy_import=True,files=sorted(files))
    (REPORT/'layout.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    # setuptools' old build/lib is generated output. Clear only its envs copy,
    # otherwise a new wheel can silently retain modules removed from the source.
    generated=(ROOT/'build/lib/envs').resolve()
    assert generated.is_relative_to((ROOT/'build/lib').resolve())
    if generated.exists():shutil.rmtree(generated)
    result=subprocess.run([sys.executable,'-m','pip','wheel','.', '--no-deps','--no-build-isolation','--wheel-dir',str(REPORT/'wheel')],cwd=ROOT,capture_output=True,text=True)
    (REPORT/'wheel_build.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    assert result.returncode==0,result.stderr
    wheel=next((REPORT/'wheel').glob('*.whl'))
    with zipfile.ZipFile(wheel) as archive:
        packaged={n for n in archive.namelist() if n.startswith('envs/')}
        expected=set(files)-{'envs/README.md'}
        assert packaged==expected,(packaged-expected,expected-packaged)
        for name in ('games/qwop/runtimes/adapter.js','games/qwop/runtimes/engine.cjs'):assert name in archive.namelist(),name
        extract=REPORT/'wheel_extract';archive.extractall(extract)
    # Fresh subprocess imports the extracted wheel, away from the checkout.
    smoke="import sys; sys.path.insert(0,sys.argv[1]); import flashgame_rl; assert 'torch' not in sys.modules; from games.qwop.runtimes import adapter_source; assert 'qwopObserve' in adapter_source(); from gymnasium.utils.env_checker import check_env; e=flashgame_rl.make('struggling'); check_env(e,skip_render_check=True); e.close(); from runtime.paths import resource_path; assert resource_path('RL/qwop_engine.cjs').is_file()"
    result=subprocess.run([sys.executable,'-c',smoke,str(extract.resolve())],cwd=REPORT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    (REPORT/'wheel.json').write_text(json.dumps(dict(file=wheel.name,bytes=wheel.stat().st_size,sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),envs_files=len(packaged),smoke='passed'),indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
    print('Clean wheel packaging and extracted-package smoke passed',flush=True)

if __name__=='__main__':main()
