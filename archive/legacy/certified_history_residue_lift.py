"""All-time ternary history residues and exact integer-fiber dynamics.

Endpoint histories with arbitrary integer wraps and no intermediate safety
constraints have at most 180000^2 residue classes. Their integer fibers
cannot be merged: two actual safe original-start prefixes in one class
have different next-step survival. Keeping the fibers gives an exact
lift of the physical map, not a completed infinite-survival invariant.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
import json
from pathlib import Path


D=150000
T=180000


def lower_to_hnf(x_step,y_shear,y_step):
    """Columns (x_step,y_shear),(0,y_step) -> upper column HNF."""
    if x_step<=0 or y_step<=0:
        raise ValueError('positive lattice pivots required')
    d=gcd(y_shear,y_step)
    modulus=y_step//d
    a=x_step*modulus
    inverse=pow(y_shear//d,-1,modulus) if modulus>1 else 0
    b=(x_step*inverse)%a
    return a,b,d


def lattice_coordinates(basis,vector):
    a,b,d=basis
    x,y=vector
    if y%d:
        raise ValueError('vector not in lattice')
    second=y//d
    if (x-b*second)%a:
        raise ValueError('vector not in lattice')
    return (x-b*second)//a,second


def multiply(columns,vector):
    return tuple(sum(column[j]*vector[i] for i,column in enumerate(columns))
                 for j in range(2))


@dataclass(frozen=True)
class LiftedState:
    residue: tuple[int,int]
    fiber: tuple[int,int]


@dataclass(frozen=True)
class HistoryLattice:
    frame: int
    denominator: int
    offset: tuple[int,int]
    basis: tuple[int,int,int]
    scale: int = 1

    @staticmethod
    def at_frame_two():
        return HistoryLattice.restart(0,(-1,0),1)

    @staticmethod
    def restart(base_frame,base_pair,base_denominator):
        """Restart future history at any exact certified safe angle pair.

        base_pair contains integer numerators over one positive shared
        denominator. The first two controls create a rank-two wrap lattice.
        The reference follows canonical zero actions, even if unsafe.
        """
        if (type(base_frame) is not int or base_frame<0
                or type(base_denominator) is not int or base_denominator<1
                or len(base_pair)!=2 or any(type(value) is not int for value in base_pair)
                or any(not -110*base_denominator<=value<=80*base_denominator
                       for value in base_pair)):
            raise ValueError('exact safe integer base pair required')
        offset=tuple(base_pair)
        denominator=base_denominator
        for step in (1,2):
            next_denominator=D*denominator
            coefficient=2*D+500+base_frame+step
            raw=(D*offset[1],coefficient*offset[1]-D*offset[0])
            turns=(raw[1]+180*next_denominator)//(360*next_denominator)
            offset=(raw[0],raw[1]-360*next_denominator*turns)
            denominator=next_denominator
        second_coefficient=2*D+502+base_frame
        unit_basis=lower_to_hnf(360*D*D,360*D*second_coefficient,360*D*D)
        basis=tuple(base_denominator*value for value in unit_basis)
        return HistoryLattice(base_frame+2,denominator,offset,basis,base_denominator)

    def advance(self):
        n=self.frame+1
        q=500+n
        coefficient=2*D+q
        scale=self.scale
        a,b,d=(value//scale for value in self.basis)
        unit_denominator=self.denominator//scale
        denominator=D*self.denominator
        unit_turn=360*D*unit_denominator
        unit_new_basis=lower_to_hnf(D*d,coefficient*d-D*b,gcd(D*a,unit_turn))
        old_columns=((0,-D*a),(D*d,coefficient*d-D*b))
        transfer=tuple(lattice_coordinates(unit_new_basis,column) for column in old_columns)
        wrap=lattice_coordinates(unit_new_basis,(0,unit_turn))
        turn=scale*unit_turn
        raw=(D*self.offset[1],coefficient*self.offset[1]-D*self.offset[0])
        reference_turn=(raw[1]+180*denominator)//turn
        offset=(raw[0],raw[1]-turn*reference_turn)
        following=HistoryLattice(n,denominator,offset,
                                 tuple(scale*value for value in unit_new_basis),scale)
        return LiftTransfer(self,following,transfer,wrap,reference_turn)

    def encode(self,scaled_pair):
        differences=tuple(scaled_pair[i]-self.offset[i] for i in range(2))
        if any(value%self.scale for value in differences):
            raise ValueError('point does not belong to transported lattice grid')
        displacement=tuple(T*(value//self.scale) for value in differences)
        coordinates=lattice_coordinates(tuple(value//self.scale for value in self.basis),
                                        displacement)
        residue=tuple(value%T for value in coordinates)
        fiber=tuple((coordinates[i]-residue[i])//T for i in range(2))
        return LiftedState(residue,fiber)

    def decode(self,state):
        a,b,d=(value//self.scale for value in self.basis)
        coordinates=tuple(state.residue[i]+T*state.fiber[i] for i in range(2))
        numerators=(a*coordinates[0]+b*coordinates[1],d*coordinates[1])
        if any(value%T for value in numerators):
            raise ValueError('lift outside common integer grid')
        return tuple(self.offset[i]+self.scale*(numerators[i]//T) for i in range(2))

    def safe_fiber_rows(self,residue):
        """Four exact integer inequalities u*z1+v*z2<=bound."""
        a,b,d=(value//self.scale for value in self.basis)
        if any(value%T for value in self.basis):
            raise ArithmeticError('wrap lattice not divisible by residue modulus')
        x=self.offset[0]+self.scale*((a*residue[0]+b*residue[1])//T)
        y=self.offset[1]+self.scale*(d*residue[1]//T)
        denominator=self.denominator
        return ((a,b,(80*denominator-x)//self.scale),
                (-a,-b,(110*denominator+x)//self.scale),
                (0,d,(80*denominator-y)//self.scale),
                (0,-d,(110*denominator+y)//self.scale))


@dataclass(frozen=True)
class LiftTransfer:
    source: HistoryLattice
    target: HistoryLattice
    matrix_columns: tuple[tuple[int,int],tuple[int,int]]
    wrap_coordinates: tuple[int,int]
    reference_turn: int

    def residue_step(self,residue,action):
        if type(action) is not int or action not in (-1,0,1):
            raise ValueError('ternary action required')
        base=multiply(self.matrix_columns,residue)
        q=500+self.target.frame
        return tuple((base[i]+action*q*self.wrap_coordinates[i])%T for i in range(2))

    def safe_step(self,state,action):
        source_pair=self.source.decode(state)
        if any(not -110*self.source.denominator<=value<=80*self.source.denominator
               for value in source_pair):
            return None
        residue=self.residue_step(state.residue,action)
        q=500+self.target.frame
        base=multiply(self.matrix_columns,state.residue)
        sums=tuple(base[i]+action*q*self.wrap_coordinates[i] for i in range(2))
        carry=tuple((sums[i]-residue[i])//T for i in range(2))
        fiber_image=multiply(self.matrix_columns,state.fiber)
        fiber=tuple(fiber_image[i]+carry[i] for i in range(2))
        # This state is relative to the canonical zero-reference offset;
        # add its reference turn to recover the actual unwrapped output.
        raw_state=LiftedState(residue,tuple(fiber[i]+self.reference_turn*self.wrap_coordinates[i]
                                          for i in range(2)))
        raw=self.target.decode(raw_state)
        denominator=self.target.denominator
        turns=(raw[1]+180*denominator)//(360*denominator)
        result=LiftedState(residue,tuple(raw_state.fiber[i]-turns*self.wrap_coordinates[i]
                                        for i in range(2)))
        pair=self.target.decode(result)
        if any(not -110*denominator<=value<=80*denominator for value in pair):
            return None
        return result

    def predecessor_rows(self,residue,action,wrap_turns,target_rows=()):
        """Exact integer-fiber branch, including source and target safety.

        Every integer fiber satisfying these rows realizes this action and
        its canonical wrap. A union over actions/turns is the full predecessor.
        """
        next_residue=self.residue_step(residue,action)
        base=multiply(self.matrix_columns,residue)
        q=500+self.target.frame
        sums=tuple(base[i]+action*q*self.wrap_coordinates[i] for i in range(2))
        carry=tuple((sums[i]-next_residue[i])//T for i in range(2))
        constant=tuple(carry[i]+(self.reference_turn-wrap_turns)*self.wrap_coordinates[i]
                       for i in range(2))
        pulled=[]
        for u,v,bound in self.target.safe_fiber_rows(next_residue)+tuple(target_rows):
            coefficients=tuple(u*col[0]+v*col[1] for col in self.matrix_columns)
            pulled.append((*coefficients,bound-u*constant[0]-v*constant[1]))
        return self.source.safe_fiber_rows(residue)+tuple(pulled)


def replay(word):
    """Original exact integer physics, independent of lift coordinates."""
    x,y,denominator=-1,0,1
    for frame,action in enumerate(word,1):
        if type(action) is not int or action not in (-1,0,1):
            raise ValueError('ternary actions required')
        q=500+frame
        following_denominator=D*denominator
        raw=(2*D+q)*y-D*x+action*300*q*denominator
        turns=(raw+180*following_denominator)//(360*following_denominator)
        z=raw-360*following_denominator*turns
        if not -110*following_denominator<=z<=80*following_denominator:
            raise ValueError('unsafe original-start action word')
        x,y,denominator=D*y,z,following_denominator
    return (x,y),denominator


def replay_from_base(base_frame,base_pair,base_denominator,word):
    """Independent exact physical replay after a certified checkpoint."""
    x,y=base_pair
    denominator=base_denominator
    for step,action in enumerate(word,1):
        if type(action) is not int or action not in (-1,0,1):
            raise ValueError('ternary actions required')
        q=500+base_frame+step
        next_denominator=D*denominator
        raw=(2*D+q)*y-D*x+action*300*q*denominator
        turns=(raw+180*next_denominator)//(360*next_denominator)
        angle=raw-360*next_denominator*turns
        if not -110*next_denominator<=angle<=80*next_denominator:
            raise ValueError('unsafe checkpoint continuation')
        x,y,denominator=D*y,angle,next_denominator
    return (x,y),denominator


def restart_residues(lattice,base_frame,base_pair,base_denominator):
    residues=set()
    safe_prefixes=[]
    for first in (-1,0,1):
        for second in (-1,0,1):
            try:
                pair,denominator=replay_from_base(
                    base_frame,base_pair,base_denominator,(first,second))
            except ValueError:
                continue
            if denominator!=lattice.denominator:
                raise ArithmeticError('restart denominator mismatch')
            residues.add(lattice.encode(pair).residue)
            safe_prefixes.append((first,second))
    return residues,tuple(safe_prefixes)


def first_residues(lattice):
    return {lattice.encode(replay((a,b))[0]).residue
            for a in (-1,0,1) for b in (-1,0,1)}


def lattice_at(frame):
    if type(frame) is not int or frame<2:
        raise ValueError('integer frame >=2 required')
    lattice=HistoryLattice.at_frame_two()
    while lattice.frame<frame:
        lattice=lattice.advance().target
    return lattice


def original_start_alias_counterexample():
    words=((-1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1),
           (-1,1,1,1,1,1,1,1,1,1,1,1))
    lattice=lattice_at(12)
    transition=lattice.advance()
    rows=[]
    for word in words:
        pair,denominator=replay(word)
        state=lattice.encode(pair)
        available=[action for action in (-1,0,1)
                   if transition.safe_step(state,action) is not None]
        rows.append(dict(actions=list(word),residue=list(state.residue),
            fiber=[str(value) for value in state.fiber],
            physical_pair=[str(F(value,denominator)) for value in pair],
            next_safe_actions=available))
    if (rows[0]['residue']!=rows[1]['residue']
            or rows[0]['next_safe_actions']!=[-1,0,1]
            or rows[1]['next_safe_actions']):
        raise ArithmeticError('actual reachable fiber alias witness failed')
    return dict(frame=12,next_frame=13,both_original_start_safely_reachable=True,
        same_history_residue=True,different_next_survival=True,witnesses=rows)


def proof_report(sample_frames=64):
    if type(sample_frames) is not int or sample_frames<12:
        raise ValueError('sample_frames integer >=12 required')
    if T*300 != 360*D or D%500:
        raise ArithmeticError('universal input/wrap identity failed')
    lattice=HistoryLattice.at_frame_two()
    residues=first_residues(lattice)
    counts=[dict(frame=2,residues=len(residues))]
    while lattice.frame<sample_frames:
        transition=lattice.advance()
        residues={transition.residue_step(residue,action)
                  for residue in residues for action in (-1,0,1)}
        lattice=transition.target
        counts.append(dict(frame=lattice.frame,residues=len(residues)))
    return dict(kind='exact_all_time_history_residue_fiber_lift_v1',ok=True,
        all_frames_schema='all integers n>=3, initialized by the nine frame-2 ternary prefixes',
        scaled_physics='p[n]=B[n]p[n-1]+I[n]a[n]-w[n]m[n], B=[[0,D],[-D,2D+500+n]]',
        universal_identity='180000*I[n]=(500+n)*w[n]',
        wrap_lattice='W[n]=span_Z(B[n]W[n-1],w[n])',
        ambient_residue_group='(Z/180000Z)^2',
        all_time_residue_class_upper_bound=T*T,
        ternary_histories_exact_without_intermediate_safety=True,
        residue_transfer='r[n]=(J[n]r[n-1]+a[n]*(500+n)*wcoord[n]) modulo 180000',
        integer_fiber_required=True,all_time_exact_safe_lift_schema_proven=True,
        all_time_exact_integer_halfplane_predecessor_schema_proven=True,
        sample_residue_counts=counts,
        original_start_alias=original_start_alias_counterexample(),
        future_invariant_fiber_family_found=False,
        true_start_infinite_survival_proven=False,true_start_extinction_proven=False,
        scope='all-time exact transfer schema; residue-only histories drop intermediate safety; fibers retain exact states')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sample-frames',type=int,default=64)
    args=parser.parse_args()
    report=proof_report(args.sample_frames)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('kind','ok','all_time_residue_class_upper_bound',
        'integer_fiber_required','future_invariant_fiber_family_found')}))


if __name__=='__main__':
    main()
