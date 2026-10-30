"""Freeze only active code/resources; never recurse into runs, archives or results."""
import hashlib
import os
from pathlib import Path
import shutil
from runtime.paths import PROJECT_ROOT

SOURCE_DIRECTORIES=('flashgame_rl','games','envs','models','algorithms','training','runtime','configs','experiments','examples','tools/benchmark')

# Build-only inputs and intermediates. Frozen runs execute from the snapshot, so
# every asset a runtime loads stays included; these are read only by prepare/
# build/validate steps, and the runtimes verify their outputs through provenance
# hashes (e.g. build_provenance.json pins ClopNative.exe).
BUILD_ONLY_DIRECTORIES=frozenset((
    'games/qwop_lyihub/vendor/third_party/pybind11',
    'games/clop/assets/native/cpp','games/clop/assets/native/obj','games/clop/assets/native/obj_scene',
    'games/clop/assets/native/src','games/clop/assets/native/shim',
    'games/clop/assets/original','games/clop/assets/simplified','games/clop/assets/training_export',
    'games/clop/assets/nape_reference','games/clop/assets/nape_r8_export','games/clop/assets/nape_worksrc',
    'games/clop/assets/gpu_tools',
))


def source_files(root=PROJECT_ROOT):
    root=Path(root)
    for name in SOURCE_DIRECTORIES:
        for directory,folders,files in os.walk(root/name):
            relative=Path(directory).relative_to(root).as_posix()
            # Prune in place so excluded trees are never listed, hashed or copied.
            folders[:]=sorted(f for f in folders if f!='__pycache__' and f'{relative}/{f}' not in BUILD_ONLY_DIRECTORIES)
            for file in sorted(files):
                if not file.endswith('.pyc'):yield Path(directory)/file
    if (root/'pyproject.toml').exists():yield root/'pyproject.toml'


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
