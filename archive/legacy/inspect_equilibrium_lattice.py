"""Inspect prime-adic patterns behind the relaxed equilibrium exclusion."""
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form

D=150000


def valuation(value,prime):
    value=abs(int(value))
    if value==0:return None
    result=0
    while value%prime==0:value//=prime;result+=1
    return result


def inspect(horizon=20):
    offset=Matrix([0,1]);generators=Matrix.zeros(2,0);power=1;rows=[]
    for t in range(1,horizon+1):
        Q=500+t;A=Matrix([[D+Q,D],[Q,D]])
        offset=A*offset
        generators=hermite_normal_form((A*generators).row_join(
            Matrix([300*Q*power,300*Q*power])).row_join(Matrix([-360*power*D,0])))
        power*=D
        lattice=hermite_normal_form(generators.row_join(Matrix([0,360*power])))
        h00,h01,h11=map(int,(lattice[0,0],lattice[0,1],lattice[1,1]))
        x,y=map(int,offset)
        rows.append(dict(t=t,q_numerator=Q,
            v3_offset_x=valuation(x,3),v3_offset_y=valuation(y,3),
            v3_h00=valuation(h00,3),v3_h01=valuation(h01,3),v3_h11=valuation(h11,3),
            v5_offset_x=valuation(x,5),v5_offset_y=valuation(y,5),
            v5_h00=valuation(h00,5),v5_h01=valuation(h01,5),v5_h11=valuation(h11,5),
            offset_mod_h11=y%h11))
    return rows


if __name__=='__main__':
    for row in inspect():print(row)
