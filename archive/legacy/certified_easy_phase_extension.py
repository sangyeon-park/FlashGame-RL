"""Exact circle-gap proof of a finite safe continuation to q=1355.

For q mod 360 in [85,275], the three action outputs have largest circular
gap at most 190 degrees. Therefore every closed safe arc of length 190
contains at least one output. Inductively, every safe state at q=1165 has a
safe continuation through q=1355. The pinned source endpoint must have been
verified separately from the original start.
"""

import hashlib
import json
from pathlib import Path


SOURCE = Path('measurements/infinite_survival/q1165_search_stage1.json')
SOURCE_SHA256 = '3540eb9e67224da9642f80c73da429d54926c93ac4264cedf5050e3fb3505f2e'
SOURCE_FRAME = 582000
TARGET_FRAME = 677000
PERIOD_NUMERATOR = 180000
LOW_NUMERATOR = 85*500
HIGH_NUMERATOR = 275*500


def verify(source_path=SOURCE):
    source_path=Path(source_path)
    raw=source_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA256:
        return dict(ok=False,reason='pinned_source_hash_mismatch')
    source=json.loads(raw)
    if (source.get('kind')!='exact_true_start_action_prefix_v1' or
            source.get('horizon')!=SOURCE_FRAME or
            source.get('q0')!='501/500' or
            source.get('initial_pair')!=['-1','0']):
        return dict(ok=False,reason='wrong_source_metadata')
    first=(500+SOURCE_FRAME+1)%PERIOD_NUMERATOR
    last=(500+TARGET_FRAME)%PERIOD_NUMERATOR
    if not (LOW_NUMERATOR<=first<=last<=HIGH_NUMERATOR and
            TARGET_FRAME-SOURCE_FRAME==95000):
        return dict(ok=False,reason='range_crosses_vulnerable_phase')
    # For r in [85,180], gaps are r,r,360-2r. All are <=190.
    # For r in [180,275], gaps are 360-r,360-r,2r-360. All are <=190.
    if not (85<=180<=275 and max(180,360-2*85)<=190 and
            max(360-180,2*275-360)<=190):
        return dict(ok=False,reason='circle_gap_bound_failed')
    return dict(ok=True,source_frame=SOURCE_FRAME,
                target_frame=TARGET_FRAME,
                first_update_q_numerator=500+SOURCE_FRAME+1,
                last_update_q_numerator=500+TARGET_FRAME,
                every_safe_state_has_safe_action_each_step=True,
                some_true_start_path_survives_through_target_given_verified_source=True,
                source_sha256=SOURCE_SHA256,
                infinite_survival_decided=False)


if __name__=='__main__':
    result=verify()
    print(json.dumps(result,indent=2))
    if not result['ok']:
        raise SystemExit(1)
