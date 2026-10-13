"""Sound finite-horizon *non-survival* certificates for the exact angle-pair map.

Each grid cell denotes every point in its closed rectangle.  Backward layers
retain any cell containing a point that could reach a retained next cell under
one of the three actions.  Retaining the entire cell makes this an outer
approximation: exclusion of the true start proves finite-horizon extinction;
inclusion says nothing about actual viability.

The certificate verifier recomputes a necessary overlap condition for every
omitted cell.  It never trusts candidate generation or a width-pruned beam.
"""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

LEFT = F(-110)
RIGHT = F(80)
PERIOD = F(360)
TRUE_START = (F(-1), F(0))
TRUE_Q0 = F(501, 500)


def exact(value):
    if isinstance(value, (float, bool)):
        raise ValueError('certificate numbers must be exact strings or integers')
    return F(value)


def ceil(value):
    return -((-value.numerator) // value.denominator)


class Grid:
    def __init__(self, step):
        self.step = exact(step)
        if self.step <= 0 or (RIGHT - LEFT) % self.step:
            raise ValueError('step must be a positive exact divisor of 190')
        self.size = int((RIGHT - LEFT) / self.step)

    def bounds(self, index):
        if not 0 <= index < self.size:
            raise IndexError(index)
        lo = LEFT + index * self.step
        return lo, lo + self.step

    def containing(self, value):
        value = F(value)
        return [i for i in range(self.size)
                if self.bounds(i)[0] <= value <= self.bounds(i)[1]]

    def all_cells(self):
        return {(i, j) for i in range(self.size) for j in range(self.size)}


def possible_successor(source, target, grid, q, action):
    """Exact existential intersection of two closed grid cells under one action.

    Source is (previous,current); target is (current,next).  Intersect their
    common current-angle interval, then test whether the affine raw-angle
    interval intersects any 360-shifted target next-angle interval.  Because
    the shared domain is a rectangle and the map is affine, interval overlap
    here is both necessary and sufficient, including tangent boundary cases.
    """
    q = exact(q)
    if q <= 0 or action not in (-1, 0, 1):
        raise ValueError('positive q and ternary action required')
    xlo, xhi = grid.bounds(source[0])
    ylo, yhi = grid.bounds(source[1])
    target_ylo, target_yhi = grid.bounds(target[0])
    zlo, zhi = grid.bounds(target[1])
    ylo, yhi = max(ylo, target_ylo), min(yhi, target_yhi)
    if ylo > yhi:
        return False
    coefficient = 2 + q / 300
    raw_lo = coefficient * ylo - xhi + action * q
    raw_hi = coefficient * yhi - xlo + action * q
    first_turn = ceil((raw_lo - zhi) / PERIOD)
    last_turn = (raw_hi - zlo) // PERIOD
    return first_turn <= last_turn


def possible_with_layer(source, next_layer, grid, q):
    # Only the next layer's previous-angle cell can overlap this current cell.
    candidate_rows = range(max(0, source[1] - 1),
                           min(grid.size, source[1] + 2))
    for action in (-1, 0, 1):
        for row in candidate_rows:
            for col in range(grid.size):
                target = (row, col)
                if target in next_layer and possible_successor(
                        source, target, grid, q, action):
                    return True
    return False


def build_outer_certificate(horizon, step=10, q0=TRUE_Q0,
                            initial=TRUE_START):
    if horizon < 0:
        raise ValueError('horizon must be nonnegative')
    grid = Grid(step)
    q0 = exact(q0)
    initial = tuple(map(exact, initial))
    if q0 <= 0 or len(initial) != 2 or not all(
            LEFT <= value <= RIGHT for value in initial):
        raise ValueError('invalid initial state or q0')
    layers = [None] * (horizon + 1)
    layers[horizon] = grid.all_cells()
    for frame in range(horizon - 1, -1, -1):
        q = q0 + F(frame, 500)
        layers[frame] = {cell for cell in grid.all_cells()
                         if possible_with_layer(cell, layers[frame + 1], grid, q)}
    return {
        'kind': 'exact_closed_grid_outer_reachability_v1',
        'scope': 'finite horizon; exclusion proves no safe action sequence',
        'horizon': horizon,
        'step': str(grid.step),
        'q0': str(q0),
        'initial_pair': [str(value) for value in initial],
        'layers': [[list(cell) for cell in sorted(layer)] for layer in layers],
    }


def _verifier_overlap(source, target, grid, q, action):
    """Independent interval-of-y feasibility check for a candidate edge."""
    xlo, xhi = grid.bounds(source[0])
    ylo, yhi = grid.bounds(source[1])
    tlo, thi = grid.bounds(target[0])
    zlo, zhi = grid.bounds(target[1])
    lower, upper = max(ylo, tlo), min(yhi, thi)
    if lower > upper:
        return False
    coefficient = 2 + q / 300
    minimum = coefficient * lower - xhi + action * q
    maximum = coefficient * upper - xlo + action * q
    first = ceil((minimum - zhi) / PERIOD)
    last = (maximum - zlo) // PERIOD
    for turns in range(first, last + 1):
        required_lower = (zlo + PERIOD * turns + xlo - action * q) / coefficient
        required_upper = (zhi + PERIOD * turns + xhi - action * q) / coefficient
        if max(lower, required_lower) <= min(upper, required_upper):
            return True
    return False


def verify_outer_certificate(certificate):
    if certificate.get('kind') != 'exact_closed_grid_outer_reachability_v1':
        raise ValueError('unsupported certificate kind')
    horizon = certificate['horizon']
    if type(horizon) is not int or horizon < 0:
        raise ValueError('invalid horizon')
    grid = Grid(certificate['step'])
    q0 = exact(certificate['q0'])
    initial = tuple(exact(value) for value in certificate['initial_pair'])
    if q0 <= 0 or len(initial) != 2 or not all(
            LEFT <= value <= RIGHT for value in initial):
        raise ValueError('invalid initial state or q0')
    if len(certificate['layers']) != horizon + 1:
        raise ValueError('wrong number of layers')
    universe = grid.all_cells()
    layers = []
    for raw_layer in certificate['layers']:
        layer = set()
        for item in raw_layer:
            if (not isinstance(item, list) or len(item) != 2 or
                    any(type(value) is not int for value in item)):
                raise ValueError('invalid grid cell')
            cell = tuple(item)
            if cell not in universe or cell in layer:
                raise ValueError('duplicate or out-of-grid cell')
            layer.add(cell)
        layers.append(layer)
    if layers[-1] != universe:
        return {'ok': False, 'reason': 'terminal_layer_incomplete'}
    for frame in range(horizon - 1, -1, -1):
        q = q0 + F(frame, 500)
        for omitted in universe - layers[frame]:
            for target in layers[frame + 1]:
                if abs(target[0] - omitted[1]) > 1:
                    continue
                for action in (-1, 0, 1):
                    if _verifier_overlap(omitted, target, grid, q, action):
                        return {'ok': False, 'reason': 'omitted_possible_cell',
                                'frame': frame, 'cell': list(omitted)}
    start_cells = {(i, j) for i in grid.containing(initial[0])
                   for j in grid.containing(initial[1])}
    excluded = not bool(start_cells & layers[0])
    return {'ok': True, 'finite_extinction_proven': excluded,
            'true_start_finite_extinction_proven': (
                excluded and initial == TRUE_START and q0 == TRUE_Q0),
            'start_cells': [list(cell) for cell in sorted(start_cells)],
            'layer_sizes': [len(layer) for layer in layers],
            'scope': ('no safe sequence of this finite horizon' if excluded else
                      'inconclusive; outer inclusion is not a survival witness')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon', type=int, default=4)
    parser.add_argument('--step', default='10')
    parser.add_argument('--q0', default=str(TRUE_Q0))
    parser.add_argument('--previous', default='-1')
    parser.add_argument('--current', default='0')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    certificate = build_outer_certificate(args.horizon, args.step, F(args.q0),
                                          (F(args.previous), F(args.current)))
    verdict = verify_outer_certificate(certificate)
    if not verdict['ok']:
        raise RuntimeError(verdict)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(certificate, indent=2), encoding='utf-8')
    print(json.dumps(verdict, indent=2))


if __name__ == '__main__':
    main()
