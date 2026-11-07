"""Mode-mixing coefficients for every kind of mode, including quadratic and cubic QNMs.

For a linear QNM the mixing into spherical mode (l, m) is the usual spherical-spheroidal coefficient (see
:mod:`bayrnr.kerr`). For nonlinear (quadratic/cubic) QNMs the angular structure is a modelling choice; BayRNR provides

``"C"`` (default)
    The nonlinear mode is assumed to have the angular dependence of the Kerr spin-weighted spheroidal harmonic with
    L = sum(l_i), M = sum(m_i) and oblateness c = chif * sum(omega_i) (with Mf = 1). Its projection onto the
    spin-weighted spherical harmonics is computed exactly with the spectral method of the ``qnm`` package. Available
    for any quadratic QNM; for cubic QNMs only (2,2,0,+)^3 into (6,6), (7,6), (8,6) and the mirror equivalents are
    currently supported.
``"BI"``, ``"BII"``
    Products of linear mixing coefficients with spin weights (-2, 0) and (-1, -1) respectively, coupled with
    spin-weighted Clebsch-Gordan-like coefficients (quadratic QNMs only).
``"D"``
    As ``"B"`` with spin weights (-2, -2) and an extra derivative-operator factor (quadratic QNMs only).

Constants and custom-frequency terms mix only into their own (l, m) mode, with coefficient 1.

An error is raised when no mixing coefficient is available, rather than silently using zero.
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np
from qnm.angular import C_and_sep_const_closest, l_min
from spherical import Wigner3j

from . import kerr
from ._config import BayRNRWarning
from .modes import Mode

__all__ = ["mixing_coefficient", "mixing_derivative", "set_mixing", "get_mixing", "PRESCRIPTIONS", "SUPPORTED_CUBIC"]

PRESCRIPTIONS = ("C", "BI", "BII", "D")

#: Cubic QNM -> spherical modes currently supported by the "C" prescription.
SUPPORTED_CUBIC = {
    ((2, 2, 0, 1),) * 3: [(6, 6), (7, 6), (8, 6)],
    ((2, -2, 0, -1),) * 3: [(6, -6), (7, -6), (8, -6)],
}

_FD_STEP = 1e-6
_L_MAX_B = 8  # truncation of the l-sums in the B and D prescriptions
_warned_default = False
_default_prescription = "C"
_user_chose = False


def set_mixing(prescription: str) -> None:
    """Set the mixing prescription used for nonlinear QNMs when a function is called without ``mixing=...``.

    ``bayrnr.set_mixing("BI")`` makes every subsequent fit (Bayesian and least squares) use prescription BI; an
    explicit ``mixing=...`` argument still takes precedence.
    """
    global _default_prescription, _user_chose
    if prescription not in PRESCRIPTIONS:
        raise ValueError(f"Unknown mixing prescription {prescription!r}; choose from {PRESCRIPTIONS}.")
    _default_prescription = prescription
    _user_chose = True


def get_mixing() -> str:
    """The mixing prescription used when none is given (``"C"`` unless changed with :func:`set_mixing`)."""
    return _default_prescription


def resolve_mixing(mixing, modes=()) -> str:
    """``mixing`` itself, or the package default for ``None`` (warning once if the default "C" is used implicitly)."""
    if mixing is None:
        mixing = _default_prescription
        if not _user_chose and any(getattr(m, "kind", None) == "nonlinear" for m in modes):
            warn_default_prescription()
    if mixing not in PRESCRIPTIONS:
        raise ValueError(f"mixing must be one of {PRESCRIPTIONS} (got {mixing!r}).")
    return mixing


def warn_default_prescription():
    """Tell the user (once per session) which nonlinear mixing prescription is being used by default."""
    global _warned_default
    if not _warned_default:
        warnings.warn(
            "Nonlinear QNMs are using the default 'C' mode-mixing prescription (the Kerr spheroidal harmonic at the "
            "summed frequency, projected onto spherical harmonics). Pass mixing='BI', 'BII' or 'D' to change this "
            "for quadratic modes (or set it once with bayrnr.set_mixing).",
            BayRNRWarning,
            stacklevel=3,
        )
        _warned_default = True


# ----------------------------------------------------------------------------------------------------------------------
# "C" prescription
# ----------------------------------------------------------------------------------------------------------------------


def _spheroidal_coefficients(L: int, M: int, c: complex, lmax: int, nsteps: int = 20):
    """Spherical-harmonic coefficients of the s=-2 spheroidal harmonic (L, M) at complex oblateness ``c``.

    The eigenvalue problem has many solutions; the one connected to (L, M) at c = 0 is followed by continuation.
    Phase/normalisation follow the ``qnm`` package (unit norm, largest coefficient real).
    """
    s = -2
    A = complex(L * (L + 1) - s * (s + 1))
    C = None
    for k in range(1, nsteps + 1):
        A, C = C_and_sep_const_closest(A, s, c * k / nsteps, M, lmax)
    return C


@lru_cache(maxsize=4096)
def _mu_C(ell: int, m: int, components: tuple, chif: float) -> complex:
    L = sum(c[0] for c in components)
    M = sum(c[1] for c in components)
    if m != M or ell < max(abs(M), 2):
        return 0.0j
    if len(components) == 3:
        allowed = SUPPORTED_CUBIC.get(components)
        if allowed is None or (ell, m) not in allowed:
            raise NotImplementedError(
                f"Mode mixing for cubic QNM {components} into spherical mode ({ell},{m}) is not available. Only "
                "(2,2,0,+)^3 into (6,6), (7,6), (8,6) (and the mirror equivalents) are currently supported."
            )
    omega_sum = sum(kerr.omega(*comp, chif, Mf=1.0) for comp in components)
    lmax = max(ell, L) + 16
    coeffs = _spheroidal_coefficients(L, M, chif * omega_sum, lmax)
    return complex(coeffs[ell - l_min(-2, M)])


# ----------------------------------------------------------------------------------------------------------------------
# "B" and "D" prescriptions (quadratic only)
# ----------------------------------------------------------------------------------------------------------------------


def _kappa(i, j, d, h, b, f, s1, s2):
    """Coupling coefficient of the product of two spin-weighted harmonics (l=d, m=b) and (l=h, m=f) onto (i, j)."""
    return (
        np.sqrt((2 * d + 1) * (2 * h + 1) * (2 * i + 1) / (4 * np.pi))
        * Wigner3j(d, h, i, -s1, -s2, s1 + s2)
        * Wigner3j(d, h, i, b, f, -j)
        * (-1) ** (j + s1 + s2)
    )


@lru_cache(maxsize=4096)
def _mu_B(ell: int, m: int, components: tuple, chif: float, prescription: str) -> complex:
    if len(components) != 2:
        raise NotImplementedError(f"The '{prescription}' mixing prescription is only available for quadratic QNMs.")
    (a, b, c, p1), (e, f, g, p2) = components
    if m != b + f:
        return 0.0j
    if prescription == "D":
        s1, s2 = -2, -2
        factor = np.sqrt((ell + 4) * (ell - 3) * (ell + 3) * (ell - 2))
    else:
        s1, s2 = (-2, 0) if prescription == "BI" else (-1, -1)
        factor = 1.0
    total = 0.0j
    for d in range(abs(s1), _L_MAX_B + 1):
        for h in range(abs(s2), _L_MAX_B + 1):
            k = _kappa(ell, m, d, h, b, f, s1, s2)
            if k == 0:
                continue
            total += kerr.mu(d, b, a, b, c, p1, chif, s=s1) * kerr.mu(h, f, e, f, g, p2, chif, s=s2) * k
    return complex(total * factor)


# ----------------------------------------------------------------------------------------------------------------------
# Public interface
# ----------------------------------------------------------------------------------------------------------------------


def _value(sph, mode: Mode, chif: float, prescription: str) -> complex:
    ell, m = sph
    if mode.kind in ("constant", "custom", "gdw"):
        return 1.0 + 0.0j if (ell, m) == mode.ell_m else 0.0j
    if mode.kind == "qnm":
        lp, mp, n, p = mode.components[0]
        return complex(kerr.mu(ell, m, lp, mp, n, p, chif))
    if prescription == "C":
        return _mu_C(ell, m, mode.components, float(chif))
    if prescription in ("BI", "BII", "D"):
        return _mu_B(ell, m, mode.components, float(chif), prescription)
    raise ValueError(f"Unknown mixing prescription {prescription!r}; choose from {PRESCRIPTIONS}.")


def mixing_coefficient(sph, mode: Mode, chif: float, prescription: str = "C") -> complex:
    """Mixing coefficient of ``mode`` into spherical-harmonic mode ``sph = (l, m)`` at remnant spin ``chif``."""
    return _value(tuple(sph), mode, chif, prescription)


def mixing_derivative(sph, mode: Mode, chif: float, prescription: str = "C") -> complex:
    """Derivative of :func:`mixing_coefficient` with respect to the remnant spin."""
    ell, m = sph
    if mode.kind in ("constant", "custom", "gdw"):
        return 0.0j
    if mode.kind == "qnm":
        lp, mp, n, p = mode.components[0]
        return complex(kerr.dmu_dchi(ell, m, lp, mp, n, p, chif))
    # Central difference, shifted inwards near the ends of the allowed spin range 0 <= chif < 1.
    lo, hi = chif - _FD_STEP, chif + _FD_STEP
    if lo < 0:
        lo, hi = 0.0, 2 * _FD_STEP
    elif hi >= 1:
        lo, hi = 1 - 1e-9 - 2 * _FD_STEP, 1 - 1e-9
    plus = _value(tuple(sph), mode, hi, prescription)
    minus = _value(tuple(sph), mode, lo, prescription)
    return (plus - minus) / (2 * _FD_STEP)
