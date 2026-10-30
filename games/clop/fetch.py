"""Prepare the pinned Flash reference, the direct CLOP backend and the default native worker."""
import argparse
import json
from pathlib import Path


def main():
    from .build import build
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tools',type=Path)
    parser.add_argument('--ruffle-only',action='store_true')
    args=parser.parse_args()
    result=dict(flash=build(tools=args.tools))
    if not args.ruffle_only:
        from .prepare_direct import prepare
        result['direct']=prepare()
        # Native exports its scene from the direct engine, so it is built second.
        from .prepare_native import prepare as prepare_native
        result['native']=prepare_native()
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
