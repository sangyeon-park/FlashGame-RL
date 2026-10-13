"""Exact convex-polygon verifier for Markov cells of the angle-pair map.

The verifier is intentionally stricter than general union containment: every
wrapped affine image piece must fit completely inside one declared successor
polygon.  A successful edge is therefore a directly checkable sufficient
condition, never an interpolation or sampling claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F

from certified_viability import LEFT,RIGHT


Point=tuple[F,F]


def _cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


@dataclass(frozen=True)
class ConvexPolygon:
    vertices:tuple[Point,...]

    def __post_init__(self):
        if len(self.vertices)<3:raise ValueError('polygon needs at least three vertices')
        if len(set(self.vertices))!=len(self.vertices):
            raise ValueError('polygon vertices must be distinct')
        area=sum(x1*y2-y1*x2 for (x1,y1),(x2,y2) in
                 zip(self.vertices,self.vertices[1:]+self.vertices[:1]))
        if area<=0:raise ValueError('vertices must be counter-clockwise')
        if any(_cross(a,b,point)<0 for a,b in
               zip(self.vertices,self.vertices[1:]+self.vertices[:1])
               for point in self.vertices):
            raise ValueError('polygon must be convex with ordered boundary')

    @staticmethod
    def rectangle(xlo,xhi,ylo,yhi):
        return ConvexPolygon(((F(xlo),F(ylo)),(F(xhi),F(ylo)),
                              (F(xhi),F(yhi)),(F(xlo),F(yhi))))


def clip_halfplane(polygon,a,b,c):
    """Intersect a convex polygon with a*x+b*y<=c, exactly."""
    vertices=polygon.vertices;result=[]
    for start,end in zip(vertices,vertices[1:]+vertices[:1]):
        fs=a*start[0]+b*start[1]-c
        fe=a*end[0]+b*end[1]-c
        inside_start=fs<=0;inside_end=fe<=0
        if inside_start:result.append(start)
        if inside_start!=inside_end:
            ratio=fs/(fs-fe)
            result.append((start[0]+ratio*(end[0]-start[0]),
                           start[1]+ratio*(end[1]-start[1])))
    # Remove consecutive duplicates produced when an edge lies on the plane.
    clean=[]
    for point in result:
        if not clean or point!=clean[-1]:clean.append(point)
    if len(clean)>1 and clean[0]==clean[-1]:clean.pop()
    if len(clean)<3:return None
    area=sum(x1*y2-y1*x2 for (x1,y1),(x2,y2) in
             zip(clean,clean[1:]+clean[:1]))
    return ConvexPolygon(tuple(clean)) if area>0 else None


def contained(inner,outer):
    """Closed convex-polygon containment by exact oriented edge tests."""
    for point in inner.vertices:
        if any(_cross(a,b,point)<0 for a,b in
               zip(outer.vertices,outer.vertices[1:]+outer.vertices[:1])):
            return False
    return True


def contains_point(polygon,point):
    return all(_cross(a,b,point)>=0 for a,b in
               zip(polygon.vertices,polygon.vertices[1:]+polygon.vertices[:1]))


def safe_polygon(polygon):
    return all(LEFT<=x<=RIGHT and LEFT<=y<=RIGHT for x,y in polygon.vertices)


def affine_wrapped_pieces(source,q,action):
    """Split by wrap branches and map (x,y)->(y,wrap(A*y-x+a*q))."""
    q=F(q);coefficient=2+q/300
    raw=[coefficient*y-x+action*q for x,y in source.vertices]
    first=int((min(raw)+180)//360)-1
    last=int((max(raw)+180)//360)+1
    pieces=[]
    for turns in range(first,last+1):
        # -180+360k <= raw <= 180+360k
        part=clip_halfplane(source,F(-1),coefficient,
                            F(180+360*turns-action*q))
        if part is None:continue
        part=clip_halfplane(part,F(1),-coefficient,
                            F(180-360*turns+action*q))
        if part is None:continue
        mapped=tuple((y,coefficient*y-x+action*q-360*turns)
                     for x,y in part.vertices)
        # An invertible determinant-one affine map preserves CCW orientation.
        pieces.append((turns,part,ConvexPolygon(mapped)))
    return tuple(pieces)


def preimage_on_branch(target,q,action,turns,clip_safe=True):
    """Exact inverse image for one declared wrap branch.

    Target coordinates are ``(current,next)``.  The returned coordinates are
    ``(previous,current)``.  Since a safe target's second coordinate lies in
    [-110,80], selecting ``raw=next+360*turns`` automatically stays inside
    that wrap branch, away from the +/-180 ambiguity.
    """
    q=F(q);coefficient=2+q/300
    vertices=tuple((coefficient*current+action*q-360*turns-following,
                    current)
                   for current,following in target.vertices)
    result=ConvexPolygon(vertices)
    if not clip_safe:return result
    for a,b,c in ((F(1),F(0),RIGHT),(-F(1),F(0),-LEFT),
                  (F(0),F(1),RIGHT),(F(0),-F(1),-LEFT)):
        result=clip_halfplane(result,a,b,c)
        if result is None:return None
    return result


def verify_markov_edge(source,q,action,targets):
    """Verify that every source point maps safely into one target polygon."""
    if not safe_polygon(source):return dict(ok=False,reason='unsafe_source')
    pieces=affine_wrapped_pieces(source,q,action)
    if not pieces:return dict(ok=False,reason='empty_image')
    details=[]
    for turns,domain,image in pieces:
        if not safe_polygon(image):
            return dict(ok=False,reason='unsafe_image',turns=turns)
        target_index=next((i for i,target in enumerate(targets)
                           if contained(image,target)),None)
        if target_index is None:
            return dict(ok=False,reason='uncovered_image',turns=turns)
        details.append(dict(turns=turns,target=target_index,
                            domain_vertices=len(domain.vertices),
                            image_vertices=len(image.vertices)))
    return dict(ok=True,pieces=details)


def _fraction(value):
    """Parse an integer or an exact JSON string such as ``"501/500"``."""
    if isinstance(value,bool) or isinstance(value,float):
        raise ValueError('certificate numbers must be integers or exact strings')
    return F(value)


def polygon_from_record(record):
    return ConvexPolygon(tuple((_fraction(x),_fraction(y))
                               for x,y in record['vertices']))


def verify_markov_certificate(certificate):
    """Verify a portable exact Markov-edge certificate.

    The certificate is intentionally data-only.  Each edge carries its exact
    q value because the physical system is time varying.  This verifies the
    listed implications; claiming an infinite controller additionally needs
    an inductive rule showing that an edge is available at every future time.
    """
    cells=tuple(polygon_from_record(item) for item in certificate['cells'])
    results=[]
    for index,edge in enumerate(certificate['edges']):
        source_index=int(edge['source'])
        action=int(edge['action'])
        target_indices=tuple(int(value) for value in edge['targets'])
        if not 0<=source_index<len(cells):
            return dict(ok=False,edge=index,reason='invalid_source')
        if action not in (-1,0,1):
            return dict(ok=False,edge=index,reason='invalid_action')
        if not target_indices or any(not 0<=value<len(cells)
                                     for value in target_indices):
            return dict(ok=False,edge=index,reason='invalid_targets')
        result=verify_markov_edge(cells[source_index],_fraction(edge['q']),
                                  action,tuple(cells[i] for i in target_indices))
        results.append(result)
        if not result['ok']:
            return dict(ok=False,edge=index,reason=result['reason'],details=result)
    return dict(ok=True,cells=len(cells),edges=len(results),results=results,
                scope=('exact listed edges only; an infinite claim requires a '
                       'separate all-time inductive edge rule'))


def verify_finite_markov_tube(certificate):
    """Verify a complete finite layered *inner* survival certificate.

    The legacy edge verifier checks only listed implications.  This wrapper
    additionally checks time, start membership, terminal safety and an edge
    for every source cell in every nonterminal layer.  Its result remains
    finite-horizon evidence, never an all-time induction.
    """
    horizon=certificate['horizon']
    sizes=certificate['layer_sizes']
    if type(horizon) is not int or horizon<1 or len(sizes)!=horizon+1 or any(
            type(size) is not int or size<1 for size in sizes):
        return dict(ok=False,reason='invalid_layer_sizes')
    if sum(sizes)!=len(certificate['cells']):
        return dict(ok=False,reason='layer_cell_count_mismatch')
    q0=_fraction(certificate['q0'])
    initial=tuple(_fraction(value) for value in certificate['initial_pair'])
    if q0<=0 or len(initial)!=2:
        return dict(ok=False,reason='invalid_initial_or_q0')
    cells=tuple(polygon_from_record(item) for item in certificate['cells'])
    if any(not safe_polygon(cell) for cell in cells):
        return dict(ok=False,reason='unsafe_cell')
    offsets=[0]
    for size in sizes:offsets.append(offsets[-1]+size)
    if not any(contains_point(cell,initial) for cell in cells[:sizes[0]]):
        return dict(ok=False,reason='initial_not_covered')
    covered=set()
    for edge in certificate['edges']:
        source=edge['source'];targets=edge['targets']
        if type(source) is not int or not 0<=source<len(cells):
            return dict(ok=False,reason='invalid_source')
        layer=next((i for i in range(horizon)
                    if offsets[i]<=source<offsets[i+1]),None)
        if layer is None:
            return dict(ok=False,reason='source_in_terminal_layer')
        if _fraction(edge['q'])!=q0+F(layer,500):
            return dict(ok=False,reason='wrong_q_for_layer')
        if not targets or any(type(target) is not int or not
                offsets[layer+1]<=target<offsets[layer+2] for target in targets):
            return dict(ok=False,reason='target_in_wrong_layer')
        covered.add(source)
    expected=set(range(offsets[horizon]))
    if covered!=expected:
        return dict(ok=False,reason='missing_layer_edge',
                    missing_sources=sorted(expected-covered))
    edges=verify_markov_certificate(certificate)
    if not edges['ok']:return edges
    return dict(ok=True,horizon=horizon,cells=len(cells),edges=edges['edges'],
                initial_pair=[str(value) for value in initial],
                true_start_finite_survival_proven=(
                    initial==(F(-1),F(0)) and q0==F(501,500)),
                scope='certified finite survival only; no all-time induction')
