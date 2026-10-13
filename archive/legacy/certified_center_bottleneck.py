"""Exact all-cycle geometry of the action-free resonant center update.

At frame F_k=180000*k-500, q=360*k. All three actions coincide modulo
360, so feedback cannot rescue a point outside the center predecessor strips.
The statements here concern arbitrary real states, not original-start
reachability or infinite survival.
"""

from fractions import Fraction as F


SAFE_LO = F(-110)
SAFE_HI = F(80)


def center_coefficient(k: int) -> F:
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    return 2 + F(6 * k, 5)


def center_vertical_band(x: F, k: int, turn: int) -> tuple[F, F]:
    """Closed y band at fixed x that maps into the safe center arc."""
    c = center_coefficient(k)
    return ((x + SAFE_LO + 360 * turn) / c,
            (x + SAFE_HI + 360 * turn) / c)


def first_full_band(x: F, k: int) -> tuple[int, tuple[F, F]]:
    """Find a full-width safe predecessor band inside [-110,80].

    For k>=1, c>=16/5>55/19. The allowable left-edge interval has
    length 190-190/c >= 360/c, one full period of left-edge locations.
    Thus every fixed safe x admits such a band, proving the width bound
    sharp. Integer ceil is exact, with no sampling or numerical tolerance.
    """
    if not SAFE_LO <= x <= SAFE_HI:
        raise ValueError("x must be safe")
    c = center_coefficient(k)
    assert c >= F(16, 5) > F(55, 19)
    lower_turn = (c * SAFE_LO - x - SAFE_LO) / 360
    turn = -((-lower_turn) // 1)
    band = center_vertical_band(x, k, turn)
    assert SAFE_LO <= band[0] < SAFE_LO + F(360, 1) / c
    assert band[1] <= SAFE_HI
    assert band[1] - band[0] == F(190, 1) / c
    return turn, band


def full_band_turns(x: F, k: int) -> range:
    """All winding numbers whose entire y band fits in the safe interval."""
    if not SAFE_LO <= x <= SAFE_HI:
        raise ValueError("x must be safe")
    c = center_coefficient(k)
    low = (c * SAFE_LO - x - SAFE_LO) / 360
    high = (c * SAFE_HI - x - SAFE_HI) / 360
    first = -((-low) // 1)
    last = high // 1
    assert last >= first
    return range(first, last + 1)


def minimum_full_band_count(k: int) -> int:
    """Uniform lower bound over every safe x, growing linearly with k."""
    c = center_coefficient(k)
    return int(((SAFE_HI - SAFE_LO) * (c - 1)) // 360)


def center_shear(x: F, y: F, k: int, turn: int) -> tuple[F, F]:
    """Affine center map on one chosen winding strip (without clipping)."""
    return y, center_coefficient(k) * y - x - 360 * turn


def center_inverse(u: F, v: F, k: int, turn: int) -> tuple[F, F]:
    """Exact inverse of center_shear on the same winding strip."""
    return center_coefficient(k) * u - v - 360 * turn, u


def center_phase(x: F, y: F, k: int) -> F:
    """Raw center output modulo 360, independent of center action."""
    return (center_coefficient(k) * y - x) % 360


def possible_center_turns(k: int) -> range:
    """Finite exact range of canonical turns for every safe source pair."""
    c = center_coefficient(k)
    minimum = (c * SAFE_LO - SAFE_HI + 180) // 360
    maximum = (c * SAFE_HI - SAFE_LO + 180) // 360
    return range(int(minimum), int(maximum) + 1)


def maximum_circular_gap(phases) -> F:
    """Largest gap between a finite nonempty set of phases on the circle."""
    ordered = sorted(set(F(phase) % 360 for phase in phases))
    if not ordered:
        raise ValueError("at least one phase required")
    return max(b - a for a, b in zip(ordered,
                                    ordered[1:] + [ordered[0] + 360]))


def phase_ensemble_covers_every_safe_arc(phases) -> bool:
    """Exact phase-set criterion for every closed 190-degree safe arc.

    The actual center arc is fixed, so this is a sufficient condition for
    reached-state survival, not a necessary condition in a given cycle.
    """
    return maximum_circular_gap(phases) <= 190


def center_fiber_width_limit(k: int) -> F:
    """Maximum length of a connected viable vertical interval at fixed x."""
    return F(190, 1) / center_coefficient(k)


def center_square_radius_limit(k: int) -> F:
    """Necessary radius for a whole axis-aligned square to survive center."""
    return F(95, 1) / center_coefficient(k)
