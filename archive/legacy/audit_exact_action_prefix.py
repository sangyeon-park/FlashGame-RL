"""Replay a from-start engine action log in exact rational angle-pair physics.

The certified prefix ends before the first action that becomes unsafe in the
exact model.  A floating-point engine continuation is never treated as proof
of exact-rational reachability past that frame.
"""
import argparse
import csv
import json
from fractions import Fraction as F
from pathlib import Path

from analyze_infinite_survival import angle_pair_transition


def fraction_hex(value):
    return dict(numerator=('-' if value.numerator<0 else '')+
                format(abs(value.numerator),'x'),
                denominator=format(value.denominator,'x'))


def audit(csv_path,max_frames=1000):
    if max_frames<1:raise ValueError('positive max_frames required')
    previous,current=F(-1),F(0);actions=[];failure=None
    with Path(csv_path).open(newline='',encoding='utf-8') as source:
        for row in csv.DictReader(source):
            frame=len(actions)+1
            if frame>max_frames:break
            if int(row['frame'])!=frame:
                raise ValueError(f'log frame discontinuity at expected {frame}')
            action=int(row['action'])
            if action not in (-1,0,1):raise ValueError('invalid action')
            q=F(500+frame,500)
            following=angle_pair_transition(previous,current,q,action)
            if not -110<=following<=80:
                failure=dict(frame=frame,action=action,
                    exact_angle_approx=float(following),
                    recorded_angle_after=row['angle_after'])
                break
            actions.append(action);previous,current=current,following
    certificate=dict(kind='exact_true_start_action_prefix_v1',
        scope='finite exact-rational survival from the original start',
        horizon=len(actions),q0='501/500',initial_pair=['-1','0'],
        actions=actions,final_pair=[str(previous),str(current)],
        source_log=str(csv_path),first_unsafe_logged_action=failure)
    return certificate


def verify_exact_action_prefix(certificate):
    if certificate.get('kind')!='exact_true_start_action_prefix_v1':
        raise ValueError('wrong certificate kind')
    if (certificate.get('initial_pair')!=['-1','0'] or
            certificate.get('q0')!='501/500'):
        return dict(ok=False,reason='wrong_true_start')
    actions=certificate['actions'];horizon=certificate['horizon']
    if type(horizon) is not int or horizon<0 or len(actions)!=horizon or any(
            type(action) is not int or action not in (-1,0,1)
            for action in actions):
        return dict(ok=False,reason='invalid_actions_or_horizon')
    previous,current=F(-1),F(0)
    for index,action in enumerate(actions):
        q=F(501+index,500)
        raw=(2+q/300)*current-previous+action*q
        next_angle=raw-360*((raw+180)//360)
        if not -110<=next_angle<=80:
            return dict(ok=False,reason='unsafe_action',frame=index+1)
        previous,current=current,next_angle
    if 'final_pair' in certificate:
        if [str(previous),str(current)]!=certificate['final_pair']:
            return dict(ok=False,reason='wrong_final_pair')
    if 'final_pair_hex' in certificate:
        if [fraction_hex(previous),fraction_hex(current)]!=certificate['final_pair_hex']:
            return dict(ok=False,reason='wrong_final_pair_hex')
    if 'final_pair' not in certificate and 'final_pair_hex' not in certificate:
        return dict(ok=False,reason='missing_final_pair')
    return dict(ok=True,horizon=horizon,
        true_start_finite_survival_proven=True,
        scope='finite survival from true start; no all-time induction')


def verify_exact_action_prefix_integer(certificate):
    """Verify long prefixes with unreduced integers and a shared denominator.

    This replays the supplied actions without consulting any search policy.
    The formula is cross-checked against the Fraction verifier in tests.
    """
    if certificate.get('kind')!='exact_true_start_action_prefix_v1':
        raise ValueError('wrong certificate kind')
    if certificate.get('initial_pair')!=['-1','0'] or certificate.get('q0')!='501/500':
        return dict(ok=False,reason='wrong_true_start')
    actions=certificate.get('actions')
    horizon=certificate.get('horizon')
    if (type(horizon) is not int or horizon<0 or
            not isinstance(actions,list) or len(actions)!=horizon or
            any(type(action) is not int or action not in (-1,0,1)
                for action in actions)):
        return dict(ok=False,reason='invalid_actions_or_horizon')
    previous,current,denominator=-1,0,1
    D=150000
    for frame,action in enumerate(actions,1):
        Q=500+frame
        next_denominator=D*denominator
        raw=(2*D+Q)*current-D*previous+action*300*Q*denominator
        next_angle=raw-360*next_denominator*((raw+180*next_denominator)//(360*next_denominator))
        if not -110*next_denominator<=next_angle<=80*next_denominator:
            return dict(ok=False,reason='unsafe_action',frame=frame)
        previous,current,denominator=D*current,next_angle,next_denominator
    final=[F(previous,denominator),F(current,denominator)]
    if 'final_pair' in certificate and [str(x) for x in final]!=certificate['final_pair']:
        return dict(ok=False,reason='wrong_final_pair')
    if 'final_pair_hex' in certificate and [fraction_hex(x) for x in final]!=certificate['final_pair_hex']:
        return dict(ok=False,reason='wrong_final_pair_hex')
    if 'final_pair' not in certificate and 'final_pair_hex' not in certificate:
        return dict(ok=False,reason='missing_final_pair')
    return dict(ok=True,horizon=horizon,
        true_start_finite_survival_proven=True,
        scope='finite survival from true start; no all-time induction')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('states_csv',type=Path)
    parser.add_argument('--max-frames',type=int,default=1000)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    certificate=audit(args.states_csv,args.max_frames)
    verdict=verify_exact_action_prefix(certificate)
    if not verdict['ok']:raise RuntimeError(verdict)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    print(json.dumps(dict(verification=verdict,
        first_unsafe_logged_action=certificate['first_unsafe_logged_action'],
        certificate=str(args.output)),indent=2))


if __name__=='__main__':main()
