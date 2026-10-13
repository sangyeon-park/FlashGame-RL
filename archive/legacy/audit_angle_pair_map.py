"""Audit the velocity-free angle-pair map against the full from-start log."""
import csv
import json
from pathlib import Path

from search_survival_path import normalize_rotation

ROOT=Path(__file__).resolve().parent
LOG=ROOT/'measurements/runs/20260920_232532_182489/states.csv'


def audit():
    rows=usable=skipped=0;maximum_error=0.;previous_before=None;seam_error=0.
    with LOG.open(encoding='utf-8',newline='') as source:
        for row in csv.DictReader(source):
            rows+=1
            if row['angle_after']=='undefined':
                skipped+=1;continue
            b=float(row['angle_before']);v=float(row['velocity_before'])
            q=float(row['input_scale']);action=int(row['action'])
            previous=normalize_rotation(b-v)
            if previous_before is not None:
                seam_error=max(seam_error,abs(previous-previous_before))
            # Preserve the source expression order for the floating-point audit.
            predicted=normalize_rotation(2*b-previous+action*q+(b/3)*q/100)
            actual=float(row['angle_after'])
            maximum_error=max(maximum_error,abs(predicted-actual))
            previous_before=b;usable+=1
    result=dict(
        source_log=str(LOG.relative_to(ROOT)),rows=rows,usable_rows=usable,
        skipped_undefined_rows=skipped,
        exact_real_identity=(
            'b_next=wrap360((2+q/300)*b_current-b_previous+a*q)'),
        true_start_angle_pair=[-1,0],
        maximum_float_reconstruction_error=maximum_error,
        maximum_previous_angle_seam_error=seam_error,
        matches_full_log=maximum_error<1e-7 and seam_error<1e-7,
        qualification=(
            'The formula is an exact real/rational identity. These tolerances only audit '
            'the recorded IEEE/SWF-order trajectory.'))
    out=ROOT/'measurements/infinite_survival/angle_pair_audit.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Result:',out)


if __name__=='__main__':audit()
