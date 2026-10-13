"""All-k center survival rows in the exact history-residue integer fiber.

The source lattice must be at F_k-1=180000*k-501. For each residue r and
integer center winding m, `center_predecessor_rows` describes exactly the
safe fiber points whose center update survives. The three center actions
coincide. This is a parametric one-frame guard, not a proof that any
original-start history reaches one of its cells in every future cycle.
"""

from __future__ import annotations

from certified_history_residue_lift import HistoryLattice, T


def center_frame(k: int) -> int:
    if type(k) is not int or k < 1:
        raise ValueError("positive integer cycle required")
    return T * k - 500


def center_turn_from_scaled_pair(pair: tuple[int, int],
                                 denominator: int, k: int) -> int:
    """Canonical center winding number using only integer arithmetic."""
    if denominator <= 0:
        raise ValueError("positive denominator required")
    x, y = pair
    raw = (10 + 6 * k) * y - 5 * x
    return (raw + 900 * denominator) // (1800 * denominator)


def center_predecessor_rows(lattice: HistoryLattice,
                            residue: tuple[int, int], k: int,
                            turn: int) -> tuple[tuple[int, int, int], ...]:
    """Exact source-safe and center-safe halfplanes on integer fiber z.

    For scaled source pair (X,Y), the center raw numerator in units 5G is
    R=(10+6k)Y-5X. The chosen center winding is safe iff
      (-550+1800m)G <= R <= (400+1800m)G.
    Including source safe rows makes the returned conjunction exact even
    when it is applied to the entire unrestricted integer fiber.
    """
    if lattice.frame != center_frame(k)-1:
        raise ValueError("lattice must be immediately before center")
    if (len(residue) != 2 or any(type(r) is not int or not 0 <= r < T
                                 for r in residue)
            or type(turn) is not int):
        raise ValueError("canonical residue and integer turn required")
    a, b, d = (value // lattice.scale for value in lattice.basis)
    if any(value % lattice.scale for value in lattice.basis):
        raise ArithmeticError("basis not divisible by scale")
    x0 = lattice.offset[0] + lattice.scale * (
        (a * residue[0] + b * residue[1]) // T)
    y0 = lattice.offset[1] + lattice.scale * (d * residue[1] // T)
    raw0 = (10 + 6*k) * y0 - 5*x0
    u = -5 * lattice.scale * a
    v = lattice.scale * ((10 + 6*k) * d - 5*b)
    g = lattice.denominator
    return lattice.safe_fiber_rows(residue) + (
        (u, v, (400 + 1800*turn)*g - raw0),
        (-u, -v, (550 - 1800*turn)*g + raw0),
    )


def satisfies_rows(fiber: tuple[int, int], rows) -> bool:
    return all(u*fiber[0] + v*fiber[1] <= bound
               for u, v, bound in rows)
