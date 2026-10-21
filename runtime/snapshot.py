"""Freeze only active code/resources; never recurse into runs, archives or results."""
import hashlib
from pathlib import Path
import shutil
from runtime.paths import PROJECT_ROOT

SOURCE_DIRECTORIES=('flashgame_rl','games','envs','models','algorithms','training','runtime','configs','experiments','examples','tools/benchmark')


def source_files(root=PROJECT_ROOT):
    for name in SOURCE_DIRECTORIES:
        directory=Path(root)/name
        for path in sorted(directory.rglob('*')):
            if 'games/qwop_lyihub/vendor/third_party/pybind11' in path.relative_to(root).as_posix():
                continue  # Build-only pinned headers; native DLL/pyd and task sources are frozen.
            if path.is_file() and '__pycache__' not in path.parts and path.suffix!='.pyc':yield path
    if (Path(root)/'pyproject.toml').exists():yield Path(root)/'pyproject.toml'


def source_hashes(root=PROJECT_ROOT):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files(root)}


def freeze_sources(destination,root=PROJECT_ROOT):
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    if destination.resolve()==Path(root).resolve():raise ValueError('Snapshot cannot overwrite the checkout')
    for path in source_files(root):
        target=destination/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
    return source_hashes(destination)
