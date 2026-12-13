"""Retrieve local-only original QWOP assets, checking the audited version."""

from runtime.paths import PROJECT_ROOT, resource_path

import hashlib
import json
import urllib.request
from pathlib import Path

SOURCES = {
    "QWOP.min.js": ("https://www.foddy.net/QWOP.min.js",
        "da9b65116d3a2ce36e8a6617ae2c9d16da8519b9ed38ae3d4ff31d7cef5b1e21"),
    "assetbundle.parcel": ("https://raw.githubusercontent.com/smanolloff/qwop-gym/01bcd0465da89796b15b5d007ad7df5bd835ff17/qwop_gym/envs/v1/game/assets/assetbundle.parcel",
        "3bee77a8d76ddc08225910d343578af3f2974e407e1faacbf3528733a7db0a83"),
}
# foddy.net answers Python's default "Python-urllib" agent with 403 Forbidden.
HEADERS = {"User-Agent": "FlashGame-RL asset fetch"}


def main():
    folder = resource_path('RL/assets/qwop')
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for name, (url, expected) in SOURCES.items():
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as response:
            data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if expected is not None and digest != expected:
            raise RuntimeError(f"{name} changed; inspect source before adapting it")
        (folder / name).write_bytes(data)
        metadata[name] = dict(url=url, sha256=digest, bytes=len(data))
    (folder / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
