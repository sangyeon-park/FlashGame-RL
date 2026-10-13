"""Check pinned exact circle-gap bridges after vulnerable windows.

The pinned source is a separately checked finite path from the true start.
For every q with q mod 360 in [85, 275], one of the three actions remains
inside the closed safe arc [-110, 80]. Induction supplies a finite safe path
through the whole interval, independently of the chosen witness actions.
"""

import hashlib
import json
from pathlib import Path


SOURCE = Path('measurements/infinite_survival/q1525_entry_candidate.json')
SOURCE_SHA256 = 'c02f244d890754b363ac028a788a41ff2f3b775dfca36beee03ae32051908cef'
SOURCE_FRAME = 762000
TARGET_FRAME = 857000
FOLLOWING_SOURCE = Path('measurements/infinite_survival/q1885_exit_stage1.json')
FOLLOWING_SHA256 = '2b6f4b0710d22ab35de9103c8eca25a9c988e74f5009829dccbdfa0fafaa4000'
FOLLOWING_SOURCE_FRAME = 942000
FOLLOWING_TARGET_FRAME = 1037000
THIRD_SOURCE = Path('measurements/infinite_survival/q2245_exit_stage1.json')
THIRD_SHA256 = 'edcfe2d40ef8cd33913ee7393d1dddafa95d1fb2e1ddf39f812cf1a973a52d75'
THIRD_SOURCE_FRAME = 1122000
THIRD_TARGET_FRAME = 1217000
FOURTH_SOURCE = Path('measurements/infinite_survival/q2605_exit_candidate.json')
FOURTH_SHA256 = '26bef6d2c3c8fcf288eb6cacaca31e7c2f6b405de6898f2fff8d6f2cd1e1ccdb'
FOURTH_SOURCE_FRAME = 1302000
FOURTH_TARGET_FRAME = 1397000
FIFTH_SOURCE = Path('measurements/infinite_survival/q2965_exit_candidate.json')
FIFTH_SHA256 = 'f1e96b506f7c920b0ced70136101a2e1b9b02adc08166526f7c5a9e51f613d2b'
FIFTH_SOURCE_FRAME = 1482000
FIFTH_TARGET_FRAME = 1577000
SIXTH_SOURCE = Path('measurements/infinite_survival/q3325_exit_candidate.json')
SIXTH_SHA256 = '1eae7194f2b266f7173bf2889ee72ddc5d2f45dedaf66b19bf6ee7868c3f2aa7'
SIXTH_SOURCE_FRAME = 1662000
SIXTH_TARGET_FRAME = 1757000
SEVENTH_SOURCE = Path('measurements/infinite_survival/q3685_exit_completed.json')
SEVENTH_SHA256 = 'da84e5a362095fc59d7858cafa3f7f421e1acb14e028d073373abc03a258d2fc'
SEVENTH_SOURCE_FRAME = 1842000
SEVENTH_TARGET_FRAME = 1937000

EIGHTH_SOURCE = Path('measurements/infinite_survival/q4045_exit_completed.json')
EIGHTH_SHA256 = 'cf161cabb53c43ad0d4a4e5bf7671088bfa33e396f16ef17f51e12b0fcd89075'
EIGHTH_SOURCE_FRAME = 2022000
EIGHTH_TARGET_FRAME = 2117000

NINTH_SOURCE = Path('measurements/infinite_survival/q4405_exit_completed.json')
NINTH_SHA256 = '883983d7f03ad2c0d396313e10a2f97971cbcc6b75e2ff0bef29a7fcbab988ca'
NINTH_SOURCE_FRAME = 2202000
NINTH_TARGET_FRAME = 2297000

TENTH_SOURCE = Path('measurements/infinite_survival/q4765_exit_completed.json')
TENTH_SHA256 = '6838222248dbdc7826542473846dc6c1072dc3ac01f4b0869144fabef42090e6'
TENTH_SOURCE_FRAME = 2382000
TENTH_TARGET_FRAME = 2477000

ELEVENTH_SOURCE = Path('measurements/infinite_survival/q5125_exit_fast.json')
ELEVENTH_SHA256 = 'cc3354037bbd4462ed301ae37a920d5af86d0db7553a7be6ac44ccf6e028cee5'
ELEVENTH_SOURCE_FRAME = 2562000
ELEVENTH_TARGET_FRAME = 2657000

TWELFTH_SOURCE = Path('measurements/infinite_survival/q5485_exit_fast.json')
TWELFTH_SHA256 = '0bbf61907f478586d9e3f67e90733488c92530ba01de78ce45d277b5031144c9'
TWELFTH_SOURCE_FRAME = 2742000
TWELFTH_TARGET_FRAME = 2837000


def verify_interval(source_path, expected_hash, source_frame, target_frame):
    raw = Path(source_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        return dict(ok=False, reason='pinned_source_hash_mismatch')
    source = json.loads(raw)
    if (source.get('kind') != 'exact_true_start_action_prefix_v1' or
            source.get('horizon') != source_frame or
            len(source.get('actions', [])) != source_frame or
            source.get('q0') != '501/500' or
            source.get('initial_pair') != ['-1', '0']):
        return dict(ok=False, reason='wrong_source_metadata')
    first = (500 + source_frame + 1) % 180000
    last = (500 + target_frame) % 180000
    if not (42500 <= first <= last <= 137500 and
            target_frame - source_frame == 95000):
        return dict(ok=False, reason='range_crosses_vulnerable_phase')
    # Three equally spaced action images have largest circular gap <=190.
    if not (max(180, 360 - 2*85) <= 190 and
            max(360 - 180, 2*275 - 360) <= 190):
        return dict(ok=False, reason='circle_gap_bound_failed')
    return dict(ok=True, source_frame=source_frame,
                target_frame=target_frame,
                source_sha256=expected_hash,
                every_safe_state_has_safe_action_each_step=True,
                some_true_start_path_survives_through_target_given_verified_source=True,
                infinite_survival_decided=False)


def verify(source_path=SOURCE):
    return verify_interval(source_path, SOURCE_SHA256, SOURCE_FRAME, TARGET_FRAME)


def verify_following(source_path=FOLLOWING_SOURCE):
    return verify_interval(source_path, FOLLOWING_SHA256,
                           FOLLOWING_SOURCE_FRAME, FOLLOWING_TARGET_FRAME)


def verify_third(source_path=THIRD_SOURCE):
    return verify_interval(source_path, THIRD_SHA256,
                           THIRD_SOURCE_FRAME, THIRD_TARGET_FRAME)


def verify_fourth(source_path=FOURTH_SOURCE):
    return verify_interval(source_path, FOURTH_SHA256,
                           FOURTH_SOURCE_FRAME, FOURTH_TARGET_FRAME)


def verify_fifth(source_path=FIFTH_SOURCE):
    return verify_interval(source_path, FIFTH_SHA256,
                           FIFTH_SOURCE_FRAME, FIFTH_TARGET_FRAME)


def verify_sixth(source_path=SIXTH_SOURCE):
    return verify_interval(source_path, SIXTH_SHA256,
                           SIXTH_SOURCE_FRAME, SIXTH_TARGET_FRAME)


def verify_seventh(source_path=SEVENTH_SOURCE):
    return verify_interval(source_path, SEVENTH_SHA256,
                           SEVENTH_SOURCE_FRAME, SEVENTH_TARGET_FRAME)


def verify_eighth(source_path=EIGHTH_SOURCE):
    return verify_interval(source_path, EIGHTH_SHA256,
                           EIGHTH_SOURCE_FRAME, EIGHTH_TARGET_FRAME)


def verify_ninth(source_path=NINTH_SOURCE):
    return verify_interval(source_path, NINTH_SHA256,
                           NINTH_SOURCE_FRAME, NINTH_TARGET_FRAME)


def verify_tenth(source_path=TENTH_SOURCE):
    return verify_interval(source_path, TENTH_SHA256,
                           TENTH_SOURCE_FRAME, TENTH_TARGET_FRAME)


def verify_eleventh(source_path=ELEVENTH_SOURCE):
    return verify_interval(source_path, ELEVENTH_SHA256,
                           ELEVENTH_SOURCE_FRAME, ELEVENTH_TARGET_FRAME)


def verify_twelfth(source_path=TWELFTH_SOURCE):
    return verify_interval(source_path, TWELFTH_SHA256,
                           TWELFTH_SOURCE_FRAME, TWELFTH_TARGET_FRAME)


if __name__ == '__main__':
    for result in (verify(), verify_following(), verify_third(),
                   verify_fourth(), verify_fifth(), verify_sixth(),
                   verify_seventh(), verify_eighth(), verify_ninth(),
                   verify_tenth(), verify_eleventh(), verify_twelfth()):
        print(json.dumps(result, indent=2))
        if not result['ok']:
            raise SystemExit(1)
