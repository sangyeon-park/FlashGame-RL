"""Exact interval certificates for the velocity-free angle-pair dynamics.

This module is deliberately independent of the MPC implementation.  It never
snaps a physical state to a grid point: a grid cell denotes every real state in
the closed box, and an action is accepted only when the complete interval image
is covered by already-certified successor cells.
"""
from dataclasses import dataclass
from fractions import Fraction as F


LEFT=F(-110)
RIGHT=F(80)
PERIOD=F(360)


@dataclass(frozen=True)
class Interval:
    lo:F
    hi:F

    def __post_init__(self):
        if self.lo>self.hi:raise ValueError('reversed interval')


@dataclass(frozen=True)
class Box:
    previous:Interval
    current:Interval


def _product_interval(first,second):
    values=(first.lo*second.lo,first.lo*second.hi,
            first.hi*second.lo,first.hi*second.hi)
    return Interval(min(values),max(values))


def raw_next_interval(box,q,action):
    """Exact hull of (2+q/300)*current-previous+action*q.

    q may itself be an interval.  The only bilinear term is
    q*(current/300+action), whose extrema occur at rectangle corners.
    """
    q=q if isinstance(q,Interval) else Interval(F(q),F(q))
    control=Interval(box.current.lo/300+action,
                     box.current.hi/300+action)
    product=_product_interval(q,control)
    return Interval(2*box.current.lo-box.previous.hi+product.lo,
                    2*box.current.hi-box.previous.lo+product.hi)


def wrapped_segments(interval):
    """Exact wrap360 image as one/two intervals in [-180,180]."""
    if interval.hi-interval.lo>=PERIOD:
        return (Interval(F(-180),F(180)),)
    first_turn=(interval.lo+180)//360
    last_turn=(interval.hi+180)//360
    if first_turn==last_turn:
        return (Interval(interval.lo-360*first_turn,
                         interval.hi-360*first_turn),)
    # Width is below one period, hence at most one wrap seam is crossed.
    return (Interval(interval.lo-360*first_turn,F(180)),
            Interval(F(-180),interval.hi-360*last_turn))


def successor_boxes(box,q,action):
    return tuple(Box(box.current,segment)
                 for segment in wrapped_segments(raw_next_interval(box,q,action)))


def safe_box(box):
    return (LEFT<=box.previous.lo<=box.previous.hi<=RIGHT and
            LEFT<=box.current.lo<=box.current.hi<=RIGHT)


class UniformGrid:
    def __init__(self,step):
        self.step=F(step)
        if self.step<=0 or (RIGHT-LEFT)%self.step:
            raise ValueError('step must be a positive exact divisor of 190')
        self.size=int((RIGHT-LEFT)/self.step)

    def interval(self,index):
        if not 0<=index<self.size:raise IndexError(index)
        lo=LEFT+index*self.step
        return Interval(lo,lo+self.step)

    def box(self,i,j):
        return Box(self.interval(i),self.interval(j))

    def covering_indices(self,interval):
        """Cells whose closed union contains interval, or None if unsafe."""
        if interval.lo<LEFT or interval.hi>RIGHT:return None
        first=max(0,int((interval.lo-LEFT)//self.step))
        if first==self.size:first-=1
        last=min(self.size-1,int((interval.hi-LEFT)//self.step))
        if interval.hi==LEFT+last*self.step and last>first:last-=1
        return range(first,last+1)


def certified_action(grid,i,j,q,next_viable):
    """Return an action whose whole cell image is in next_viable, else None."""
    box=grid.box(i,j)
    for action in (-1,0,1):
        successors=successor_boxes(box,q,action)
        if not all(safe_box(item) for item in successors):continue
        covered=True
        for item in successors:
            rows=grid.covering_indices(item.previous)
            cols=grid.covering_indices(item.current)
            if rows is None or cols is None:
                covered=False;break
            if any((row,col) not in next_viable for row in rows for col in cols):
                covered=False;break
        if covered:return action
    return None


def backward_finite_horizon(q0,horizon,step):
    """Conservative exact-cell viability for q_t=q0+t/500.

    The terminal layer is the full safe grid.  Returned layer zero contains
    only cells certified to survive every one of the requested transitions.
    """
    if horizon<0:raise ValueError('negative horizon')
    q0=F(q0);grid=UniformGrid(step)
    viable={(i,j) for i in range(grid.size) for j in range(grid.size)}
    counts=[len(viable)];first_policy={}
    for t in range(horizon-1,-1,-1):
        q=q0+F(t,500);current=set();policy={}
        for i in range(grid.size):
            for j in range(grid.size):
                action=certified_action(grid,i,j,q,viable)
                if action is not None:
                    current.add((i,j));policy[(i,j)]=action
        viable=current;counts.append(len(viable))
        if t==0:first_policy=policy
    counts.reverse()
    return dict(grid=grid,viable=viable,first_policy=first_policy,
                viable_counts=counts)


def frozen_invariant(q,step,max_iterations=1000):
    """Greatest certified grid invariant for a frozen q (diagnostic only)."""
    q=F(q);grid=UniformGrid(step)
    viable={(i,j) for i in range(grid.size) for j in range(grid.size)}
    counts=[len(viable)];policy={}
    for _ in range(max_iterations):
        current=set();next_policy={}
        for i in range(grid.size):
            for j in range(grid.size):
                action=certified_action(grid,i,j,q,viable)
                if action is not None:
                    current.add((i,j));next_policy[(i,j)]=action
        counts.append(len(current));policy=next_policy
        if current==viable:
            return dict(grid=grid,viable=current,policy=policy,
                        viable_counts=counts,converged=True)
        viable=current
    return dict(grid=grid,viable=viable,policy=policy,
                viable_counts=counts,converged=False)
