"""Exact fixed-frame integer-fiber union cover checks for induction search.

Z3 decides all integer fibers in the supplied source cell. A SAT result
is independently replayed with the original rational physics. UNSAT is
scoped to one fixed frame and the specific supplied target family; it
does not by itself prove an all-future invariant.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from certified_history_residue_lift import D,T,LiftedState,lattice_at


HERE=Path(__file__).resolve().parent
PRIVATE_Z3=HERE/'.proof-deps'
if PRIVATE_Z3.exists():
    sys.path.insert(0,str(PRIVATE_Z3))
try:
    import z3
except ImportError:
    z3=None


def is_integer_row(row):
    return (type(row) in (list,tuple) and len(row)==3
            and all(type(value) is int for value in row))


def rows_hold(rows,fiber):
    return all(u*fiber[0]+v*fiber[1]<=bound for u,v,bound in rows)


def fixed_cover(lattice,source_residue,source_rows,target_families,
                timeout_ms=30000,proof_path=None):
    """Check source∩safe⊂union of three legal next-state targets.

    target_families maps residue tuples to finite lists of row tuples.
    Each cell is intersected with target safety automatically.
    """
    if z3 is None:
        raise RuntimeError('Install z3-solver into .proof-deps to run the checker')
    if (len(source_residue)!=2 or any(type(value) is not int or not 0<=value<T
                                      for value in source_residue)
            or any(not is_integer_row(row) for row in source_rows)
            or type(timeout_ms) is not int or timeout_ms<1):
        raise ValueError('invalid source residue, rows, or timeout')
    for residue,cells in target_families.items():
        if (len(residue)!=2 or any(type(value) is not int or not 0<=value<T
                                  for value in residue)
                or type(cells) not in (list,tuple)
                or any(any(not is_integer_row(row) for row in cell) for cell in cells)):
            raise ValueError('invalid target family')
    transfer=lattice.advance()
    context=z3.Context(proof=True)
    x,y=z3.Ints('fiber_x fiber_y',ctx=context)
    fiber=(x,y)

    def condition(rows,coordinates=fiber):
        return z3.And(*[u*coordinates[0]+v*coordinates[1]<=bound
                        for u,v,bound in rows])

    source_all=lattice.safe_fiber_rows(source_residue)+tuple(source_rows)
    solver=z3.Solver(ctx=context)
    solver.set(timeout=timeout_ms)
    solver.add(condition(source_all))
    existence=solver.check()
    if existence==z3.unknown:
        return dict(kind='fixed_integer_fiber_cover_v1',status='unknown',
                    stage='source_nonempty',reason=solver.reason_unknown(),
                    all_future_invariant_proven=False)
    if existence==z3.unsat:
        return dict(kind='fixed_integer_fiber_cover_v1',status='empty_source',
                    source_nonempty=False,cover_proven_vacuously=True,
                    all_future_invariant_proven=False)

    first_model=solver.model()
    first_fiber=(first_model.eval(x).as_long(),first_model.eval(y).as_long())
    solver.push()
    solver.add(z3.Or(x!=first_fiber[0],y!=first_fiber[1]))
    another=solver.check()
    multiple=(True if another==z3.sat else
              False if another==z3.unsat else None)
    second_fiber=(solver.model().eval(x).as_long(),
                  solver.model().eval(y).as_long()) if another==z3.sat else None
    if second_fiber is not None and (second_fiber==first_fiber
                                    or not rows_hold(source_all,second_fiber)):
        raise ArithmeticError('distinct source point did not replay')
    solver.pop()

    solver.push()
    a,b,d=(value//lattice.scale for value in lattice.basis)
    px_unit=(a*source_residue[0]+b*source_residue[1])//T+a*x+b*y
    py_unit=d*source_residue[1]//T+d*y
    denominator=transfer.target.denominator
    unit_denominator=denominator//lattice.scale
    no_target=[]
    for action in (-1,0,1):
        turns=z3.Int(f'turns_{action}',ctx=context)
        coefficient=2*D+500+transfer.target.frame
        raw_constant=coefficient*lattice.offset[1]-D*lattice.offset[0] \
            +action*300*(500+transfer.target.frame)*lattice.denominator
        raw_units=raw_constant//lattice.scale+coefficient*py_unit-D*px_unit
        remainder=raw_units+180*unit_denominator-360*unit_denominator*turns
        solver.add(0<=remainder,remainder<360*unit_denominator)
        next_residue=transfer.residue_step(source_residue,action)
        cells=target_families.get(next_residue,())
        if not cells:
            continue
        base=tuple(sum(transfer.matrix_columns[i][j]*source_residue[i]
                       for i in range(2)) for j in range(2))
        sums=tuple(base[i]+action*(500+transfer.target.frame)*transfer.wrap_coordinates[i]
                   for i in range(2))
        carry=tuple((sums[i]-next_residue[i])//T for i in range(2))
        new_fiber=tuple(sum(transfer.matrix_columns[i][j]*fiber[i]
                            for i in range(2)) +carry[j]
                        +(transfer.reference_turn-turns)*transfer.wrap_coordinates[j]
                        for j in range(2))
        safe_rows=transfer.target.safe_fiber_rows(next_residue)
        no_target.append(z3.Not(z3.Or(*[
            condition(safe_rows+tuple(cell),new_fiber) for cell in cells])))
    solver.add(*no_target)
    result=solver.check()
    report=dict(kind='fixed_integer_fiber_cover_v1',frame=lattice.frame,
        next_frame=transfer.target.frame,source_residue=list(source_residue),
        source_nonempty=True,source_extra_rows=len(source_rows),
        source_has_distinct_integer_fibers=multiple,
        distinct_source_fiber_witnesses=(
            [[str(value) for value in fiber] for fiber in (first_fiber,second_fiber)]
            if second_fiber is not None else None),
        target_cell_count=sum(map(len,target_families.values())),
        solver_version=z3.get_version_string(),
        all_future_invariant_proven=False)
    if result==z3.unknown:
        report.update(status='unknown',stage='cover',reason=solver.reason_unknown())
        return report
    if result==z3.unsat:
        report.update(status='covered',all_source_integer_fibers_covered=True)
        if proof_path is not None:
            path=Path(proof_path)
            proof_text=str(solver.proof())
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(proof_text,encoding='utf-8')
            report['z3_proof_path']=str(path)
            report['z3_proof_sha256']=hashlib.sha256(proof_text.encode()).hexdigest()
        return report

    model=solver.model()
    witness=(model.eval(x).as_long(),model.eval(y).as_long())
    if not rows_hold(source_all,witness):
        raise ArithmeticError('solver source model did not replay')
    source_state=lattice.encode(lattice.decode(LiftedState(source_residue,witness)))
    if source_state.fiber!=witness:
        raise ArithmeticError('solver source fiber roundtrip failed')
    pair=lattice.decode(source_state)
    successes=[]
    for action in (-1,0,1):
        q=500+transfer.target.frame
        raw=(2*D+q)*pair[1]-D*pair[0]+action*300*q*lattice.denominator
        turns=(raw+180*denominator)//(360*denominator)
        next_angle=raw-360*denominator*turns
        if not -110*denominator<=next_angle<=80*denominator:
            if transfer.safe_step(source_state,action) is not None:
                raise ArithmeticError('lift disagrees with direct unsafe physics')
            successes.append(dict(action=action,safe=False,in_target=False))
            continue
        original_pair=(D*pair[1],next_angle)
        following=transfer.target.encode(original_pair)
        if (transfer.safe_step(source_state,action)!=following
                or transfer.target.decode(following)!=original_pair):
            raise ArithmeticError('lift disagrees with direct safe physics')
        target_rows=transfer.target.safe_fiber_rows(following.residue)
        member=any(rows_hold(target_rows+tuple(cell),following.fiber)
                   for cell in target_families.get(following.residue,()))
        successes.append(dict(action=action,safe=True,in_target=member))
        if member:
            raise ArithmeticError('solver hole has an independently replayed target action')
    pair_bits=max(abs(value).bit_length() for value in pair)
    report.update(status='uncovered',all_source_integer_fibers_covered=False,
        witness_fiber=[str(value) for value in witness],
        witness_scaled_pair=([str(value) for value in pair] if pair_bits<8192 else None),
        witness_pair_max_bits=pair_bits,
        witness_approx_pair=[value/lattice.denominator for value in pair],
        witness_actions=successes,
        independently_replayed_uncovered=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate',type=Path,help='JSON fixed-frame source and target fiber rows')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--proof',type=Path)
    args=parser.parse_args()
    candidate=json.loads(args.candidate.read_text(encoding='utf-8'))
    lattice=lattice_at(candidate['frame'])
    targets={tuple(map(int,key.split(','))):cells
             for key,cells in candidate['target_families'].items()}
    result=fixed_cover(lattice,tuple(candidate['source_residue']),
                       candidate.get('source_rows',()),targets,
                       candidate.get('timeout_ms',30000),args.proof)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
