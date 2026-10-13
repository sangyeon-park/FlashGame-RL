"""Exact convex image coverage by a UNION of successor polygons.

Unlike certified_markov.verify_markov_edge, an image may straddle several
successor cells. At the next layer their actions can differ. This is a local
primitive for controlled induction, NOT an all-future or reachability proof.

All polygons here have positive area and are closed. Subtraction retains
closures of positive-area outside pieces. A finite union of closed polygons
covers a full-dimensional closed polygon iff no positive-area remainder
exists: an uncovered boundary point also has a relatively open uncovered
neighborhood containing positive area. Thus dropping degenerate remainders
is sound for THIS coverage question, never for extinction or thin sources.
"""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path

from certified_markov import (affine_wrapped_pieces, clip_halfplane,
    contains_point, polygon_from_record, safe_polygon)


def subtract_polygon(source, removed):
    """Closures of positive-area pieces outside a closed convex polygon."""
    active = source
    remainder = []
    vertices = removed.vertices
    for start, end in zip(vertices, vertices[1:] + vertices[:1]):
        if active is None:
            break
        dx, dy = end[0] - start[0], end[1] - start[1]
        # CCW inside is cross(edge,point-start)>=0, or a*x+b*y<=c.
        a, b, c = dy, -dx, dy*start[0] - dx*start[1]
        outside = clip_halfplane(active, -a, -b, -c)
        if outside is not None:
            remainder.append(outside)
        active = clip_halfplane(active, a, b, c)
    return tuple(remainder)


def verify_union_coverage(source, targets):
    targets = tuple(targets)
    remaining = (source,)
    for target in targets:
        remaining = tuple(piece for cell in remaining
                          for piece in subtract_polygon(cell, target))
        if not remaining:
            return dict(ok=True, covered_by_union=True)
    witness_cell = remaining[0]
    point = tuple(sum(vertex[axis] for vertex in witness_cell.vertices)
                  / len(witness_cell.vertices) for axis in (0, 1))
    # An interior point of a full-dimensional remainder lies strictly
    # outside every subtracted closed target. Check the reported witness.
    if not contains_point(source, point) or any(contains_point(t, point) for t in targets):
        raise ArithmeticError('polygon subtraction produced an invalid witness')
    return dict(ok=False, reason='uncovered_image',
        uncovered_point=[str(value) for value in point],
        positive_area_remainder_count=len(remaining))


def verify_branching_edge(source, q, action, targets):
    targets = tuple(targets)
    if type(action) is not int or action not in (-1, 0, 1):
        raise ValueError('ternary integer action required')
    if isinstance(q, (bool, float)) or F(q) <= 0:
        raise ValueError('positive exact q required')
    if not safe_polygon(source) or any(not safe_polygon(t) for t in targets):
        return dict(ok=False, reason='unsafe_cell')
    if not targets:
        return dict(ok=False, reason='empty_successor_union')
    pieces = affine_wrapped_pieces(source, F(q), action)
    if not pieces:
        return dict(ok=False, reason='empty_image')
    details = []
    for turns, domain, image in pieces:
        if not safe_polygon(image):
            return dict(ok=False, reason='unsafe_image', turns=turns)
        result = verify_union_coverage(image, targets)
        if not result['ok']:
            return dict(result, turns=turns)
        details.append(dict(turns=turns, covered_by_successor_union=True,
                            successor_count=len(targets)))
    return dict(ok=True, pieces=details,
        scope='one exact edge; successor cell selection may depend on the resulting state')


def verify_certificate(certificate):
    if certificate.get('kind') != 'exact_branching_union_edges_v1':
        raise ValueError('unsupported certificate kind')
    cells = tuple(polygon_from_record(record) for record in certificate['cells'])
    results = []
    for index, edge in enumerate(certificate['edges']):
        source = edge['source']
        targets = edge['targets']
        if (type(source) is not int or not 0 <= source < len(cells) or
                not targets or any(type(t) is not int or not 0 <= t < len(cells)
                                   for t in targets)):
            return dict(ok=False, edge=index, reason='invalid_cell_reference')
        result = verify_branching_edge(cells[source], edge['q'], edge['action'],
                                       tuple(cells[t] for t in targets))
        results.append(result)
        if not result['ok']:
            return dict(ok=False, edge=index, details=result,
                        all_future_induction_proven=False)
    return dict(ok=True, results=results, all_future_induction_proven=False,
        true_start_infinite_survival_proven=False,
        scope='listed local edges only; requires time coverage, all-k rules and a reached base')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path)
    args = parser.parse_args()
    result = verify_certificate(json.loads(args.certificate.read_text(encoding='utf-8')))
    print(json.dumps(result, indent=2))
    if not result['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
