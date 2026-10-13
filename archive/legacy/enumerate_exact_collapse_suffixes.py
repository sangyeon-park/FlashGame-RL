"""Enumerate every safe short action suffix from a reached exact entry state.

Only the common entry state is certified reachable by its source action log.
The output is the complete finite set of safe suffix words from that state;
it does not represent every state reachable at the same time from the start.
"""

import argparse
import hashlib
import json
from pathlib import Path

from continue_exact_prefix import state_from_endpoint, fast_pair
from exact_integer_walk import State


def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def enumerate_suffixes(source, horizon):
    if not 1 <= horizon <= source['horizon']:
        raise ValueError('invalid horizon')
    state=state_from_endpoint(source)
    for action in reversed(source['actions'][-horizon:]):
        state.rewind(action)
    entry_frame=state.frame
    entry_pair=fast_pair(state)
    suffixes=[];endpoints=[];nodes=0

    def visit(current, word):
        nonlocal nodes
        nodes+=1
        if len(word)==horizon:
            suffixes.append(list(word))
            endpoints.append(fast_pair(current))
            return
        for action, following, _ in current.candidates():
            child=State(current.frame+1,150000*current.current,following,
                        150000*current.denominator)
            visit(child,word+(action,))

    visit(state,())
    return dict(kind='exact_reached_collapse_suffix_set_v1',
        source_horizon=source['horizon'],entry_frame=entry_frame,
        horizon=horizon,entry_pair_approx=entry_pair,
        nominal_suffix=source['actions'][-horizon:],
        suffixes=suffixes,safe_prefix_tree_nodes=nodes,
        endpoint_ranges_approx=[
            [min(point[i] for point in endpoints),
             max(point[i] for point in endpoints)] for i in range(2)],
        complete_for_this_reached_entry=True,
        scope='finite safe suffixes from one reached entry state')


def verify_suffixes(certificate,source):
    if (certificate.get('kind')!='exact_reached_collapse_suffix_set_v1' or
            certificate.get('source_horizon')!=source.get('horizon')):
        return dict(ok=False,reason='wrong_kind_or_source_horizon')
    expected=enumerate_suffixes(source,certificate['horizon'])
    for field in ('entry_frame','nominal_suffix','suffixes',
                  'safe_prefix_tree_nodes'):
        if certificate.get(field)!=expected[field]:
            return dict(ok=False,reason='mismatch',field=field)
    return dict(ok=True,entry_frame=expected['entry_frame'],
        horizon=expected['horizon'],safe_suffix_words=len(expected['suffixes']),
        complete_for_this_reached_entry=True,
        all_time_reachability_proven=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--horizon',type=int,default=9)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=json.loads(args.source.read_text(encoding='utf-8'))
    certificate=enumerate_suffixes(source,args.horizon)
    certificate['source_sha256']=source_hash(args.source)
    verdict=verify_suffixes(certificate,source)
    if not verdict['ok']:raise RuntimeError(verdict)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    print(json.dumps(dict(verification=verdict,
        entry_pair_approx=certificate['entry_pair_approx'],
        endpoint_ranges_approx=certificate['endpoint_ranges_approx'],
        output=str(args.output)),indent=2))


if __name__=='__main__':main()
