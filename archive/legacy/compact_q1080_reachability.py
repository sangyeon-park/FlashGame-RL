"""Exact linear-size mixed-integer representation of center reachability.

Let D=150000, P=360D, Q_n=500+n, and y_-1=-1, y_0=0.  Every exact
safe trajectory obeys

    D*y_n = (2D+Q_n)*y_(n-1) - D*y_(n-2) + u_n,
    u_n = 300*Q_n*a_n - P*m_n,
    a_n in {-1,0,1}, m_n an integer wrap count.

Conversely, if u_n has one of these three residues modulo P and y_n is
safe, then some legal action and its canonical wrap realize that update.
The width of the safe interval (190) is less than one wrap period (360),
so the safe output fixes the wrap count uniquely for that action.

The last q=1080 update has 300*Q_n=3P, making all actions equivalent.
Its predecessor is viable exactly in four rational strips. Combining
the recurrence constraints with those strips gives an existential
mixed-integer linear formula with O(number of frames) variables and
constraints for whether the
original start can survive that center. Formula construction is exact;
no SAT/UNSAT result for q=1080 is claimed.

Keeping the integer residue condition matters: the convex hull of the
first two true-start successors already contains the unreachable zero
equilibrium, which would survive forever in a convex outer abstraction.
"""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from exact_backward_viability import Cell, clip


D = 150000
P = 360*D
LEFT, RIGHT = F(-110), F(80)
TRUE_Q0 = F(501, 500)
TRUE_START = (F(-1), F(0))


def ceil(value):
    value = F(value)
    return -((-value.numerator)//value.denominator)


def _q_numerator(frame, q0):
    if type(frame) is not int or frame < 1:
        raise ValueError('positive frame required')
    first = F(q0)*500
    if first.denominator != 1 or first <= 0:
        raise ValueError('q0 must be a positive multiple of 1/500')
    return int(first)+frame-1


def control_residues(frame, q0=TRUE_Q0):
    Q = _q_numerator(frame, q0)
    return tuple(sorted({(-300*Q) % P, 0, (300*Q) % P}))


def universal_control_bounds(frame, q0=TRUE_Q0):
    """Bounds on u from three safe angles, independent of the action."""
    Q = _q_numerator(frame, q0)
    return -57000000-80*Q, 57000000+110*Q


def possible_controls(frame, q0=TRUE_Q0):
    """Finite exact alphabet for an update among safe states."""
    lower, upper = universal_control_bounds(frame, q0)
    values = set()
    for residue in control_residues(frame, q0):
        first = ceil(F(lower-residue, P))
        last = (upper-residue)//P
        values.update(residue+P*multiple for multiple in range(first,last+1))
    return tuple(sorted(values))


def center_strips(q):
    """All safe one-step strips at a positive multiple of 360."""
    q = F(q)
    if q <= 0 or q.denominator != 1 or q.numerator % 360:
        raise ValueError('positive integer multiple of 360 required')
    c = 2+q/300
    raw_min = c*LEFT-RIGHT
    raw_max = c*RIGHT-LEFT
    first = ceil((raw_min-RIGHT)/360)
    last = (raw_max-LEFT)//360
    return tuple((m, LEFT+360*m, RIGHT+360*m)
                 for m in range(first,last+1))


def center_can_survive(previous, current, q=1080):
    previous,current = F(previous),F(current)
    q = F(q)
    if not (LEFT <= previous <= RIGHT and LEFT <= current <= RIGHT):
        return False
    raw = (2+q/300)*current-previous
    return any(lower <= raw <= upper for _,lower,upper in center_strips(q))


def center_safe_polygons(q=1080):
    """Exact safe-square intersection for each center strip, including edges."""
    coefficient = 2+F(q)/300
    square = Cell.rectangle(LEFT,RIGHT,LEFT,RIGHT)
    result = []
    for turns, lower, upper in center_strips(q):
        cell = clip(square, -1, coefficient, upper)
        cell = clip(cell, 1, -coefficient, -lower) if cell else None
        if cell:
            result.append((turns,cell))
    return tuple(result)


def polygon_area(cell):
    """Exact area of a convex cell, with zero for segments and points."""
    vertices = cell.vertices
    if len(vertices) < 3:
        return F(0)
    return abs(sum(x*y2-y*x2 for (x,y),(x2,y2) in
                   zip(vertices,vertices[1:]+vertices[:1])))/2


def first_step_convex_alias():
    """Exact witness that convexly joining two first actions imports zero."""
    outputs = {action: tuple((TRUE_START[1],z) for z,a,_ in
                              wrapped_successors(*TRUE_START,1) if a == action)
               for action in (-1,0,1)}
    if any(len(outputs[action]) != 1 for action in (-1,0,1)):
        raise AssertionError('first-step action unexpectedly unsafe')
    low, high = outputs[-1][0], outputs[0][0]
    low_weight, high_weight = F(500,501), F(1,501)
    if (low != (F(0),-F(1,500)) or high != (F(0),F(1)) or
            tuple(low_weight*low[i]+high_weight*high[i]
                  for i in (0,1)) != (F(0),F(0))):
        raise AssertionError('exact convex alias failed')
    return dict(lower_action_state=[str(v) for v in low],
                zero_action_state=[str(v) for v in high],
                convex_weights=[str(low_weight),str(high_weight)],
                origin_in_convex_hull=True,
                origin_reachable_at_first_step=False)


def wrapped_successors(previous, current, frame, q0=TRUE_Q0):
    """Independent direct action enumeration for small exact checks."""
    previous,current = F(previous),F(current)
    q = F(_q_numerator(frame,q0),500)
    for action in (-1,0,1):
        raw = (2+q/300)*current-previous+action*q
        turns = (raw+180)//360
        following = raw-360*turns
        if LEFT <= following <= RIGHT:
            yield following, action, turns


def residue_successors(previous, current, frame, q0=TRUE_Q0):
    """The same safe outputs through the finite u alphabet."""
    previous,current = F(previous),F(current)
    Q = _q_numerator(frame,q0)
    for u in possible_controls(frame,q0):
        following = (F(2*D+Q)*current-D*previous+u)/D
        if LEFT <= following <= RIGHT:
            yield following, u


def _smt_int(value):
    value = int(value)
    return str(value) if value >= 0 else f'(- {-value})'


def _smt_fraction(value):
    value = F(value)
    if value.denominator == 1:
        return _smt_int(value.numerator)
    fraction = f'(/ {value.numerator if value.numerator >= 0 else _smt_int(value.numerator)} {value.denominator})'
    return fraction


def emit_transfer_block(stream, *, start_frame, end_frame,
                        start_previous, start_current, q0=TRUE_Q0):
    """Emit an exact block relation using only its two boundary angles.

    The caller declares or supplies start_previous and start_current as
    SMT Real expressions. Adjacent blocks compose by passing the returned
    endpoint pair to the next block; every internal u retains its residue.
    """
    if (type(start_frame) is not int or type(end_frame) is not int or
            start_frame < 0 or end_frame < start_frame):
        raise ValueError('invalid block frames')
    _q_numerator(1,q0)
    for frame in range(start_frame+1,end_frame+1):
        Q = _q_numerator(frame,q0)
        yn = f'y_{frame}'
        previous = (start_current if frame == start_frame+1
                    else f'y_{frame-1}')
        older = (start_previous if frame == start_frame+1 else
                 start_current if frame == start_frame+2 else
                 f'y_{frame-2}')
        un = f'u_{frame}'
        lower, upper = universal_control_bounds(frame,q0)
        residues = control_residues(frame,q0)
        stream.write(f'(declare-const {yn} Real)\n')
        stream.write(f'(declare-const {un} Int)\n')
        stream.write(f'(assert (and (<= (- 110) {yn}) (<= {yn} 80)))\n')
        stream.write(f'(assert (and (<= {_smt_int(lower)} {un}) (<= {un} {upper})))\n')
        options = ' '.join(f'(= (mod {un} {P}) {residue})'
                           for residue in residues)
        stream.write(f'(assert (or {options}))\n')
        stream.write(f'(assert (= (* {D} {yn}) (+ (* {2*D+Q} {previous}) '
                     f'(* (- {D}) {older}) (to_real {un}))))\n')
    if end_frame == start_frame:
        return start_previous,start_current
    if end_frame == start_frame+1:
        return start_current,f'y_{end_frame}'
    return f'y_{end_frame-1}',f'y_{end_frame}'


def write_center_formula(stream, *, q0=TRUE_Q0, pre_steps=539499,
                         initial=TRUE_START, target_turn=None):
    """Stream an exact SMT-LIB reachability query, without solving it."""
    q0 = F(q0)
    initial = tuple(map(F, initial))
    if (type(pre_steps) is not int or pre_steps < 0 or q0 <= 0 or
            len(initial) != 2 or
            not all(LEFT <= value <= RIGHT for value in initial)):
        raise ValueError('invalid initial state or number of steps')
    _q_numerator(1,q0)
    center_q = q0+F(pre_steps,500)
    strips = center_strips(center_q)
    if target_turn is not None:
        if type(target_turn) is not int or target_turn not in (
                turn for turn,_,_ in strips):
            raise ValueError('target turn is absent from the center strips')
        strips = tuple(item for item in strips if item[0] == target_turn)
    c = 2+center_q/300
    stream.write('(set-logic QF_LIRA)\n')
    stream.write('; exact safe original-start paths through the collapse center\n')
    stream.write(f'; center q={center_q}, pre-center frame={pre_steps}\n')
    previous,current = emit_transfer_block(
        stream,start_frame=0,end_frame=pre_steps,
        start_previous=_smt_fraction(initial[0]),
        start_current=_smt_fraction(initial[1]),q0=q0)
    expression = f'(- (* {c.numerator} {current}) (* {c.denominator} {previous}))'
    alternatives = ' '.join(
        f'(and (<= {_smt_int(c.denominator*lo)} {expression}) '
        f'(<= {expression} {_smt_int(c.denominator*hi)}))'
        for _,lo,hi in strips)
    stream.write(f'(assert (or {alternatives}))\n')
    stream.write('(check-sat)\n')
    return dict(center_q=str(center_q), pre_steps=pre_steps,
                center_strip_count=len(strips),
                center_turns=[m for m,_,_ in strips],
                target_turn=target_turn,
                real_angle_variables=pre_steps,
                integer_control_variables=pre_steps,
                true_start=(q0 == TRUE_Q0 and initial == TRUE_START and
                            pre_steps == 539499),
                solved=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--pre-steps', type=int, default=539499)
    parser.add_argument('--q0', default=str(TRUE_Q0))
    parser.add_argument('--previous', default='-1')
    parser.add_argument('--current', default='0')
    parser.add_argument('--turn', type=int,
                        help='emit one center strip; omit for the union')
    args = parser.parse_args()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', encoding='utf-8') as stream:
            result = write_center_formula(stream, q0=F(args.q0),
                pre_steps=args.pre_steps,
                initial=(F(args.previous),F(args.current)),
                target_turn=args.turn)
        result['output'] = str(args.output)
    else:
        from io import StringIO
        if args.pre_steps > 1000:
            target_q = F(args.q0)+F(args.pre_steps,500)
            strips = center_strips(target_q)
            if args.turn is not None and args.turn not in (
                    turn for turn,_,_ in strips):
                raise ValueError('target turn is absent from the center strips')
            result = dict(center_q=str(target_q),
                          pre_steps=args.pre_steps,
                          center_strip_count=(1 if args.turn is not None
                                              else len(strips)),
                          target_turn=args.turn,
                          real_angle_variables=args.pre_steps,
                          integer_control_variables=args.pre_steps,
                          formula_generated=False,
                          solved=False,
                          note='pass --output to stream the full formula')
        else:
            result = write_center_formula(StringIO(), q0=F(args.q0),
                pre_steps=args.pre_steps,
                initial=(F(args.previous),F(args.current)),
                target_turn=args.turn)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
