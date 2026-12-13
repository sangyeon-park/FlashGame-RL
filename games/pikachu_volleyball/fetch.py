"""Fetch the audited upstream modules without bundling third-party game code."""
import hashlib
import json
from pathlib import Path
import urllib.request

ASSETS = Path(__file__).parent / 'assets'
MANIFEST = ASSETS / 'provenance.json'
DUCKLL_MANIFEST = ASSETS / 'duckll_provenance.json'


def verify_assets():
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if not manifest['files']:
        raise RuntimeError('Pikachu source manifest has no audited hashes')
    for name, entry in manifest['files'].items():
        path = ASSETS / 'upstream' / name
        if not path.exists():
            raise FileNotFoundError('Run python -m games.pikachu_volleyball.fetch first')
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise RuntimeError(f'Pikachu upstream source changed: {path}')
    return manifest


def verify_duckll_assets():
    manifest = json.loads(DUCKLL_MANIFEST.read_text(encoding='utf-8'))
    folder = ASSETS / 'duckll_upstream'
    for name, entry in manifest['files'].items():
        path = folder / ('ui.original.js' if name == 'ui.js' else name)
        if not path.exists():
            raise FileNotFoundError('Run python -m flashgame_rl fetch-pikachu to fetch DuckLL')
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise RuntimeError(f'DuckLL upstream source changed: {path}')
    expected = "export * from '../../duckll_ui.mjs';\n"
    if (folder/'ui.js').read_text(encoding='utf-8') != expected:
        raise RuntimeError('DuckLL DOM-free UI shim changed; run fetch-pikachu')
    return manifest


def main():
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    folder = ASSETS / 'upstream'
    folder.mkdir(parents=True, exist_ok=True)
    for name, entry in manifest['files'].items():
        with urllib.request.urlopen(entry['url'], timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != entry['sha256']:
            raise RuntimeError(f'Upstream hash mismatch for {name}')
        (folder / name).write_bytes(content)
    # Display-only art for the optional browser player / recorder; never used by training.
    for name, entry in manifest.get('display_assets', {}).items():
        target = Path(__file__).parent / 'human_play' / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == entry['sha256']:
            continue
        with urllib.request.urlopen(entry['url'], timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != entry['sha256']:
            raise RuntimeError(f'Upstream hash mismatch for {name}')
        target.write_bytes(content)
    duckll = json.loads(DUCKLL_MANIFEST.read_text(encoding='utf-8'))
    folder = ASSETS / 'duckll_upstream'
    folder.mkdir(parents=True, exist_ok=True)
    for name, entry in duckll['files'].items():
        with urllib.request.urlopen(entry['url'], timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != entry['sha256']:
            raise RuntimeError(f'DuckLL hash mismatch for {name}')
        (folder/('ui.original.js' if name == 'ui.js' else name)).write_bytes(content)
    (folder/'ui.js').write_text("export * from '../../duckll_ui.mjs';\n",encoding='utf-8')
    print(json.dumps(dict(original=verify_assets(),duckll=verify_duckll_assets()), indent=2))


if __name__ == '__main__':
    main()
