"""Load the original Python API, compiled from pinned unmodified C++ sources."""
import hashlib,importlib.util,json,os,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
VENDOR=ROOT/'vendor'
DLL_SHA256='7e4efccb76fd157321bb9e41bbf643ad501e37c205aed0198fb60b89159964be'
_reference=None

def reference_module():
    global _reference
    if _reference is not None:return _reference
    dll=VENDOR/'bin/running_physics.dll'
    if hashlib.sha256(dll.read_bytes()).hexdigest()!=DLL_SHA256:
        raise RuntimeError('LYiHub DLL differs from the pinned distribution')
    extension=VENDOR/'bin/_running_env.cp310-win_amd64.pyd'
    if not extension.exists():raise RuntimeError('Build the original LYiHub extension first')
    existing=sys.modules.get('_running_env')
    if existing is not None and Path(existing.__file__).resolve()!=extension.resolve():
        raise RuntimeError('Another _running_env binary is already loaded')
    selected=os.environ.get('RUNNING_PHYSICS_DLL')
    if selected and Path(selected).resolve()!=dll.resolve():
        raise RuntimeError('RUNNING_PHYSICS_DLL points to a different backend')
    os.environ['RUNNING_PHYSICS_DLL']=str(dll)
    spec=importlib.util.spec_from_file_location('qwop_lyihub_original_api',VENDOR/'scripts/running_env.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    _reference=module
    return module

def provenance():
    return json.loads((ROOT/'provenance.json').read_text(encoding='utf-8-sig'))
