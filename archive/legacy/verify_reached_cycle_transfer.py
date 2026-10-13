"""Independently recompute a reached one-cycle tube report from its sources."""

import argparse
import json
from pathlib import Path

from certified_reached_cycle_transfer import digest,verify_transfer


def verify_report(report,source_path,target_path,verify_full_target=False):
    if report.get('kind')!='exact_reached_cycle_transfer_v1':
        return dict(ok=False,reason='wrong_kind')
    if (report.get('source_sha256')!=digest(source_path) or
            report.get('target_sha256')!=digest(target_path)):
        return dict(ok=False,reason='source_hash_mismatch')
    source=json.loads(Path(source_path).read_text(encoding='utf-8'))
    target=json.loads(Path(target_path).read_text(encoding='utf-8'))
    margin=report.get('uniform_nominal_margin_at_least','')
    if (not isinstance(margin,str) or not margin.startswith('1/') or
            not margin[2:].isdigit()):
        return dict(ok=False,reason='invalid_margin')
    scale=int(margin[2:])
    lipschitz=report.get('per_step_supnorm_lipschitz_at_most')
    recomputed=verify_transfer(source,target,scale,lipschitz,
                               verify_full_target)
    if not recomputed['ok']:
        return recomputed
    for key,value in recomputed.items():
        if report.get(key)!=value:
            return dict(ok=False,reason='report_mismatch',field=key)
    return dict(ok=True,steps=recomputed['steps'],
        finite_cycle_tube_verified=True,all_k_induction_proven=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('source',type=Path)
    parser.add_argument('target',type=Path)
    parser.add_argument('--verify-full-target',action='store_true')
    args=parser.parse_args()
    report=json.loads(args.report.read_text(encoding='utf-8'))
    verdict=verify_report(report,args.source,args.target,args.verify_full_target)
    print(json.dumps(verdict,indent=2))
    if not verdict['ok']:raise SystemExit(1)


if __name__=='__main__':main()
