"""Recompute a complete safe-suffix set from its reached source prefix."""

import argparse
import json
from pathlib import Path

from enumerate_exact_collapse_suffixes import source_hash,verify_suffixes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate',type=Path)
    parser.add_argument('source',type=Path)
    args=parser.parse_args()
    certificate=json.loads(args.certificate.read_text(encoding='utf-8'))
    if certificate.get('source_sha256')!=source_hash(args.source):
        verdict=dict(ok=False,reason='source_hash_mismatch')
    else:
        source=json.loads(args.source.read_text(encoding='utf-8'))
        verdict=verify_suffixes(certificate,source)
    print(json.dumps(verdict,indent=2))
    if not verdict['ok']:raise SystemExit(1)


if __name__=='__main__':main()
