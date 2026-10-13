"""Build a bounded exact branching Markov tube by backward action splitting.

Every retained cell has one independently checkable action/target edge.  The
width limit only discards otherwise valid cells, so it can cause a false
negative but never a false safety claim.  This is the first candidate generator
for the later all-k control-collapse induction.
"""
import argparse
import json
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path

from build_backward_markov_tube import polygon_area,point_edge_distance
from build_finite_markov_tube import choose_nominal_action,polygon_record
from certified_markov import (LEFT,RIGHT,ConvexPolygon,contained,contains_point,
                              preimage_on_branch,verify_finite_markov_tube)


OUT=Path('measurements/infinite_survival')


@dataclass(frozen=True)
class Candidate:
    polygon:ConvexPolygon
    action:int
    target:int
    turns:int


def _ceil(value):
    return -((-value.numerator)//value.denominator)


def possible_turns(target,q,action):
    """Conservative exact wrap-branch range for safe source coordinates."""
    q=F(q);coefficient=2+q/300
    raw_lo=coefficient*LEFT-RIGHT+action*q
    raw_hi=coefficient*RIGHT-LEFT+action*q
    target_values=[following for _,following in target.vertices]
    first=_ceil((raw_lo-max(target_values))/360)
    last=(raw_hi-min(target_values))//360
    return range(first,int(last)+1)


def predecessors(target,q,target_index):
    result=[]
    for action in (-1,0,1):
        for turns in possible_turns(target,q,action):
            polygon=preimage_on_branch(target,q,action,turns)
            if polygon is not None:
                result.append(Candidate(polygon,action,target_index,turns))
    return result


def prune(candidates,width,nominal):
    """Drop duplicates/contained cells, then apply a conservative width cap."""
    unique={candidate.polygon.vertices:candidate for candidate in candidates}
    ordered=sorted(unique.values(),key=lambda item:(
        contains_point(item.polygon,nominal),
        float(polygon_area(item.polygon))),reverse=True)
    # Exact pairwise polygon containment becomes expensive as rational
    # numerators grow.  Preselection merely discards valid cells, which is a
    # permitted conservative false negative for this bounded generator.
    ordered=ordered[:max(width*3,width)]
    maximal=[]
    for candidate in ordered:
        cx=[x for x,_ in candidate.polygon.vertices]
        cy=[y for _,y in candidate.polygon.vertices]
        candidate_box=(min(cx),max(cx),min(cy),max(cy))
        covered=False
        for item,item_box in maximal:
            if (item_box[0]<=candidate_box[0] and
                candidate_box[1]<=item_box[1] and
                item_box[2]<=candidate_box[2] and
                candidate_box[3]<=item_box[3] and
                contained(candidate.polygon,item.polygon)):
                covered=True;break
        if covered:
            continue
        maximal.append((candidate,candidate_box))
    maximal_candidates=[item for item,_ in maximal]
    if len(maximal_candidates)<=width:
        return maximal_candidates,len(unique),len(maximal_candidates)
    ranked=sorted(maximal_candidates,key=lambda item:(
        contains_point(item.polygon,nominal),
        polygon_area(item.polygon)),reverse=True)
    return ranked[:width],len(unique),len(maximal_candidates)


def nominal_sequence(initial,q0,horizon):
    states=[(F(initial[0]),F(initial[1]))]
    for frame in range(horizon):
        previous,current=states[-1]
        # Preserve the exact known equilibrium when it is the requested
        # reference; the margin-greedy tie-break otherwise drifts toward the
        # asymmetric centre of [-110,80].
        if previous==0 and current==0:
            following=F(0)
        else:
            _,following=choose_nominal_action(previous,current,q0+F(frame,500))
        states.append((current,following))
    return states


def build(horizon,width,q0=F(501,500),initial=(F(-1),F(0))):
    if horizon<1 or width<1:raise ValueError('positive horizon and width required')
    q0=F(q0);initial=(F(initial[0]),F(initial[1]))
    states=nominal_sequence(initial,q0,horizon)
    layers=[None]*(horizon+1);links=[None]*horizon;stats=[]
    layers[horizon]=[ConvexPolygon.rectangle(-110,80,-110,80)]
    for frame in range(horizon-1,-1,-1):
        q=q0+F(frame,500);raw=[]
        for target_index,target in enumerate(layers[frame+1]):
            raw.extend(predecessors(target,q,target_index))
        kept,unique_count,maximal_count=prune(raw,width,states[frame])
        if not kept:raise ValueError(f'no retained predecessor at frame {frame}')
        layers[frame]=[item.polygon for item in kept];links[frame]=kept
        stats.append(dict(frame=frame,raw=len(raw),unique=unique_count,
                          maximal=maximal_count,retained=len(kept),
                          nominal_cells=sum(contains_point(item.polygon,states[frame])
                                            for item in kept)))

    offsets=[];total=0
    for layer in layers:offsets.append(total);total+=len(layer)
    cells=[polygon_record(cell) for layer in layers for cell in layer]
    edges=[]
    for frame,items in enumerate(links):
        for local_source,item in enumerate(items):
            edges.append({'source':offsets[frame]+local_source,
                          'q':str(q0+F(frame,500)),'action':item.action,
                          'targets':[offsets[frame+1]+item.target]})
    start_indices=[i for i,cell in enumerate(layers[0])
                   if contains_point(cell,states[0])]
    certificate={
        'description':'bounded exact backward branching Markov tube',
        'scope':'finite candidate; width pruning is conservative; no infinity claim',
        'horizon':horizon,'width':width,'q0':str(q0),
        'initial_pair':[str(value) for value in initial],
        'layer_sizes':[len(x) for x in layers],
        'cells':cells,'edges':edges,
    }
    metrics={
        'layer_sizes':[len(x) for x in layers],
        'generation_stats':list(reversed(stats)),
        'true_start_cells':start_indices,
        'true_start_certified':bool(start_indices),
        'largest_true_start_area_approx':max(
            (float(polygon_area(layers[0][i])) for i in start_indices),default=0),
        'largest_true_start_edge_distance_approx':max(
            (point_edge_distance(layers[0][i],states[0]) for i in start_indices),default=0),
    }
    return certificate,metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon',type=int,default=32)
    parser.add_argument('--width',type=int,default=128)
    parser.add_argument('--q0',default='501/500')
    parser.add_argument('--previous',default='-1')
    parser.add_argument('--current',default='0')
    args=parser.parse_args()
    certificate,metrics=build(args.horizon,args.width,F(args.q0),
                              (F(args.previous),F(args.current)))
    verification=verify_finite_markov_tube(certificate)
    if not verification['ok']:raise RuntimeError(verification)
    OUT.mkdir(parents=True,exist_ok=True)
    q_name=str(F(args.q0)).replace('/','_')
    stem=f'branching_markov_tube_q{q_name}_{args.horizon}_w{args.width}'
    path=OUT/f'{stem}.json';path.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    # Keep the verification report compact; the detailed edge results are
    # reproducible from the certificate and unnecessarily large here.
    report={'certificate':str(path),'horizon':args.horizon,'width':args.width,
            'metrics':metrics,
            'verification':{key:verification[key] for key in ('ok','cells','edges','scope')},
            'infinite_survival_proven':False}
    report_path=OUT/f'{stem}_verification.json'
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));print('Report:',report_path)


if __name__=='__main__':main()
