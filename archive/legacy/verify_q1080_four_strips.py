"""Replay a shared true-start prefix, then verify all four q=1080 strips."""

import argparse
import hashlib
import json
from pathlib import Path

from verify_q1080_intersection import (
    BASE, BASE_SHA256, verify_intersection,
)
from verify_rebased_exact_prefix import verify


SOURCE = Path('measurements/infinite_survival/q1080_suffix_source_539400.json')
SOURCE_SHA256 = '9690da6807f97f9feae218ed006a71be14e5ebc5223000fd4fcfae4cabc9737c'
WITNESS_DIR = Path('measurements/infinite_survival/q1080_strips_coarse')


def verify_all():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        return dict(ok=False,reason='shared_source_hash_mismatch')
    shared = verify(BASE,SOURCE,BASE_SHA256)
    if not shared['ok'] or shared['horizon'] != 539400:
        return dict(ok=False,reason='shared_source_replay_failed',detail=shared)
    intersections = {}
    for turn in (-2,-1,0,1):
        candidate = WITNESS_DIR/f'q1080_turn_{turn}.json'
        result = verify_intersection(candidate,SOURCE,SOURCE_SHA256)
        if (not result['ok'] or result['turn'] != turn or
                not result['strict_interior']):
            return dict(ok=False,reason='strip_replay_failed',
                        expected_turn=turn,detail=result)
        intersections[str(turn)] = result
    return dict(ok=True,scope='original exact start to q=1080',
                base_sha256=BASE_SHA256,
                shared_source_frame=539400,
                shared_source_sha256=SOURCE_SHA256,
                shared_source_checked_steps=shared['checked_candidate_steps'],
                witness_checked_steps_each=100,
                all_four_safe_strips_reachable=True,
                finite_extinction_at_q1080=False,
                infinite_survival_decided=False,
                intersections=intersections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    report = verify_all()
    rendered = json.dumps(report,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(rendered+'\n',encoding='utf-8')
    print(rendered)
    if not report['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
