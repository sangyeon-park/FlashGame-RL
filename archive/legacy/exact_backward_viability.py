"""Exact all-action predecessor polygons for short finite horizons.

Unlike a fixed-action survival tube, this operator includes every action and
every wrap branch. Points and line segments are retained, because dropping
zero-area branches would make an extinction conclusion unsound.

The number of polygons can grow quickly; this is a local exact primitive,
not a long-horizon extinction certificate for the original start.
"""

from dataclasses import dataclass
from fractions import Fraction as F


Point = tuple[F, F]
LEFT, RIGHT = F(-110), F(80)


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def normalized(vertices):
    """Return a CCW convex cell, retaining points and segments."""
    unique = []
    for item in vertices:
        point = (F(item[0]), F(item[1]))
        if point not in unique:
            unique.append(point)
    if not unique:
        return None
    if len(unique) <= 2:
        return Cell(tuple(unique))
    area2 = sum(x1*y2-y1*x2 for (x1,y1),(x2,y2) in
                zip(unique, unique[1:]+unique[:1]))
    if area2 == 0:
        endpoints = (min(unique), max(unique))
        return Cell((endpoints[0],) if endpoints[0] == endpoints[1]
                    else endpoints)
    if area2 < 0:
        unique.reverse()
    return Cell(tuple(unique))


@dataclass(frozen=True)
class Cell:
    vertices: tuple[Point, ...]

    @staticmethod
    def rectangle(xlo, xhi, ylo, yhi):
        if F(xlo) > F(xhi) or F(ylo) > F(yhi):
            raise ValueError('inverted rectangle')
        return normalized(((xlo,ylo),(xhi,ylo),(xhi,yhi),(xlo,yhi)))

    def contains(self, point):
        p = (F(point[0]), F(point[1]))
        v = self.vertices
        if len(v) == 1:
            return p == v[0]
        if len(v) == 2:
            return (cross(v[0],v[1],p) == 0 and
                    min(v[0][0],v[1][0]) <= p[0] <= max(v[0][0],v[1][0]) and
                    min(v[0][1],v[1][1]) <= p[1] <= max(v[0][1],v[1][1]))
        return all(cross(a,b,p) >= 0 for a,b in zip(v,v[1:]+v[:1]))


def clip(cell, a, b, c):
    """Closed intersection with a*x+b*y<=c, including tangencies."""
    a,b,c = F(a),F(b),F(c)
    v = cell.vertices
    def value(p):
        return a*p[0]+b*p[1]-c
    if len(v) == 1:
        return cell if value(v[0]) <= 0 else None
    edges = [(v[0],v[1])] if len(v) == 2 else list(zip(v,v[1:]+v[:1]))
    result = []
    for start,end in edges:
        fs,fe = value(start),value(end)
        if fs <= 0:
            result.append(start)
        if (fs < 0 < fe or fe < 0 < fs or
                (fs > 0 and fe == 0) or (fs == 0 and fe > 0) or
                (fs < 0 and fe == 0) or (fs == 0 and fe < 0)):
            if fs != fe:
                t = fs/(fs-fe)
                result.append((start[0]+t*(end[0]-start[0]),
                               start[1]+t*(end[1]-start[1])))
        if len(v) == 2 and fe <= 0:
            result.append(end)
    return normalized(result)


def ceil_fraction(value):
    return -((-value.numerator)//value.denominator)


def predecessor_branches(target, q):
    """Exact union of safe one-step predecessors of a safe target cell.

    Yields (action, wrap_turns, predecessor). A target must lie in the
    safe square. For such targets the inverse branch maps into the
    principal wrap interval automatically.
    """
    q = F(q)
    if q <= 0 or any(not (LEFT <= x <= RIGHT and LEFT <= y <= RIGHT)
                     for x,y in target.vertices):
        raise ValueError('positive q and safe target required')
    coefficient = 2+q/300
    zlo = min(p[1] for p in target.vertices)
    zhi = max(p[1] for p in target.vertices)
    for action in (-1,0,1):
        raw_min = coefficient*LEFT-RIGHT+action*q
        raw_max = coefficient*RIGHT-LEFT+action*q
        first = ceil_fraction((raw_min-zhi)/360)
        last = (raw_max-zlo)//360
        for turns in range(first,last+1):
            mapped = normalized((coefficient*y+action*q-360*turns-z,y)
                                for y,z in target.vertices)
            for a,b,c in ((1,0,RIGHT),(-1,0,-LEFT),
                          (0,1,RIGHT),(0,-1,-LEFT)):
                if mapped is None:
                    break
                mapped = clip(mapped,a,b,c)
            if mapped is not None:
                yield action, turns, mapped


def prune_contained(cells):
    """Remove cells contained in another cell without changing the union."""
    kept = []
    for cell in cells:
        if any(all(other.contains(vertex) for vertex in cell.vertices)
               for other in kept):
            continue
        kept = [other for other in kept if not all(
            cell.contains(vertex) for vertex in other.vertices)]
        kept.append(cell)
    return tuple(kept)


def viable_layers(q0, horizon, prune=True):
    """Build exact backward viability unions for a small horizon."""
    if type(horizon) is not int or horizon < 0:
        raise ValueError('nonnegative integer horizon required')
    q0 = F(q0)
    layers = [None]*(horizon+1)
    layers[-1] = (Cell.rectangle(LEFT,RIGHT,LEFT,RIGHT),)
    for frame in range(horizon-1,-1,-1):
        q = q0+F(frame,500)
        found = {}
        for target in layers[frame+1]:
            for _,_,source in predecessor_branches(target,q):
                found[source.vertices] = source
        layers[frame] = prune_contained(found.values()) if prune else tuple(found.values())
    return layers
