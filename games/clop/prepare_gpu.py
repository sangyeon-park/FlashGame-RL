"""Build the complete experimental CUDA Nape program from pinned local sources."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from .build import ROOT
from .prepare_direct import fetch

ACORN_URL='https://registry.npmjs.org/acorn/-/acorn-8.14.0.tgz'
ACORN_SHA256='04c1f5545e4e9140e288bb56b4cbbc4ffd730213e6331330e2bcefc649462104'


def prepare(*,output=None):
    if not (ROOT/'assets/direct_provenance.json').exists():
        raise RuntimeError('Prepare pinned direct assets first: python -m games.clop.prepare_direct')
    target=ROOT/'assets/gpu_tools'
    archive=target/'acorn.tgz'
    fetch(ACORN_URL,ACORN_SHA256,archive)
    with tarfile.open(archive,'r:gz') as source:
        for member in source.getmembers():
            destination=(target/member.name).resolve()
            if not destination.is_relative_to(target.resolve()) or member.issym() or member.islnk():
                raise RuntimeError('Unsafe parser archive member')
            if member.isdir():destination.mkdir(parents=True,exist_ok=True)
            elif member.isfile():
                destination.parent.mkdir(parents=True,exist_ok=True)
                with source.extractfile(member) as data:destination.write_bytes(data.read())
            else:raise RuntimeError('Unsupported parser archive member')
    from .gpu_runtime import prepare_gpu
    folder=prepare_gpu(output)
    files=['code.bin','functions.bin','headers.bin','keys.bin','values.bin','captures.bin','constants.bin']
    metadata=json.loads((folder/'program.json').read_text(encoding='utf-8'))
    metadata['parser']=dict(version='8.14.0',url=ACORN_URL,archive_sha256=ACORN_SHA256)
    metadata['generated_sha256']={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in files}
    metadata['owned_source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('gpu_*') if p.is_file()}
    (folder/'program.json').write_text(json.dumps(metadata)+'\n',encoding='utf-8')
    return dict(folder=str(folder),objects=metadata['objects'],properties=metadata['properties'],functions=len(metadata['functions']),
                unsupported_helpers=metadata['unsupported'],scope='entire original-source Nape physics on CUDA; experimental interpreter')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path)
    a=p.parse_args();print(json.dumps(prepare(output=a.output),indent=2))
