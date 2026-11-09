"""Kerr quasinormal-mode frequencies and spherical-spheroidal mixing coefficients.

Values come from the ``qnm`` package (Stein 2019, arXiv:1908.10377), interpolated in spin with cubic splines so that
they can be evaluated quickly at any spin. Spin derivatives are taken analytically from the same splines.

The method used by ``qnm`` breaks down for the (2, m, 8) overtones of m = 0, 1, 2, which approach the imaginary axis
and split into a multiplet. For these the Cook & Zalutskiy tables (zenodo.org/records/10093311) are downloaded on
first use and cached; higher overtones of these (l, m) are re-indexed accordingly (as in ``qnmfits``).

Conventions follow ``qnmfits``: a mode is labelled (l, m, n, p) with p = +1 for regular modes and p = -1 for mirror
modes, whose frequencies are ``-conj(omega)``. Frequencies are returned in units of the total mass when the remnant
mass ``Mf`` is given in those units.
"""

from __future__ import annotations

import urllib.request
from functools import cache

import h5py
import numpy as np
import qnm as qnm_package
from scipy.interpolate import UnivariateSpline

from ._config import cache_dir

__all__ = ["omega", "domega_dchi", "mu", "dmu_dchi", "omega_horizon", "omega_light_ring", "domega_light_ring_dchi"]

# (l, m, n) of the known multiplets (Cook & Zalutskiy). Both members are stored as n and n + 1.
_MULTIPLETS = [(2, 0, 8), (2, 1, 8), (2, 2, 8)]
_COOK_URL = "https://zenodo.org/records/10093311/files/KerrQNM_{n:02}.h5?download=1"


class _Splines:
    """Cubic splines in spin for one (s, l, m, n) sequence: omega and the mixing coefficients for each l'."""

    def __init__(self, spins, omegas, mus, l_min):
        self.l_min = l_min
        self.omega = self._pair(spins, omegas)
        self.mu = [self._pair(spins, c) for c in mus.T]

    @staticmethod
    def _pair(spins, values):
        re = UnivariateSpline(spins, values.real, s=0)
        im = UnivariateSpline(spins, values.imag, s=0)
        return (re, im), (re.derivative(), im.derivative())

    @staticmethod
    def _eval(pair, chif, derivative):
        re, im = pair[1] if derivative else pair[0]
        value = re(chif) + 1j * im(chif)
        return complex(value) if np.ndim(value) == 0 else value


def _cook_file(n: int):
    path = cache_dir() / f"KerrQNM_{n:02}.h5"
    if not path.exists():
        print(f"bayrnr: downloading Cook & Zalutskiy QNM table KerrQNM_{n:02}.h5 (one-off) ...")
        # Download to a temporary name so an interrupted download is not mistaken for a complete file.
        tmp = path.with_suffix(".h5.part")
        urllib.request.urlretrieve(_COOK_URL.format(n=n), tmp)
        tmp.rename(path)
    return path


@cache
def _splines(ell: int, m: int, n: int, s: int = -2) -> _Splines:
    """Splines for the regular-branch sequence with signed azimuthal number ``m``."""
    l_min = max(abs(m), abs(s))

    if s == -2:
        for ellp, mp, nprime in _MULTIPLETS:
            if (ell, m) == (ellp, mp) and n in (nprime, nprime + 1):
                with h5py.File(_cook_file(nprime), "r") as f:
                    data = np.array(f[f"n{nprime:02}/m{m:+03}/{{{ell},{m},{{{nprime},{n - nprime}}}}}"])
                spins = data[:, 0]
                omegas = data[:, 1] + 1j * data[:, 2]
                mus = data[:, 5::2] + 1j * data[:, 6::2]
                return _Splines(spins, omegas, mus, l_min)

    # Above a multiplet the qnm package's overtone index is one lower than ours.
    n_load = n
    for ellp, mp, nprime in _MULTIPLETS:
        if (ell, m) == (ellp, mp) and n > nprime + 1:
            n_load -= 1

    seq = qnm_package.modes_cache(s, ell, m, n_load)
    spins = np.asarray(seq.a)
    omegas = np.asarray(seq.omega)
    mus = np.asarray(seq.C)
    return _Splines(spins, omegas, mus, l_min)


def _check_spin(chif):
    c = np.asarray(chif)
    if np.any(c < 0) or np.any(c >= 1):
        raise ValueError(f"The remnant spin magnitude chif must satisfy 0 <= chif < 1 (got {chif}).")


def _omega(ell, m, n, p, chif, derivative):
    _check_spin(chif)
    sp = _splines(ell, m * p, n)
    w = _Splines._eval(sp.omega, chif, derivative)
    if p == -1:
        w = -np.conjugate(w)
    return w


def omega(ell: int, m: int, n: int, p: int, chif, Mf=1.0):
    r"""Complex QNM frequency :math:`\omega_{\ell m n p}(\chi_f) / M_f`.

    Parameters
    ----------
    ell, m, n, p : int
        Mode label; ``p = +1`` for regular modes and ``-1`` for mirror modes.
    chif : float or array_like
        Dimensionless remnant spin magnitude, ``0 <= chif < 1``.
    Mf : float or array_like
        Remnant mass, in the units in which the frequency is wanted (usually the total binary mass).
    """
    return _omega(ell, m, n, p, chif, False) / Mf


def domega_dchi(ell: int, m: int, n: int, p: int, chif, Mf=1.0):
    """Derivative of :func:`omega` with respect to the remnant spin (at fixed ``Mf``)."""
    return _omega(ell, m, n, p, chif, True) / Mf


def _mu(ell, m, ellp, mp, nprime, p, chif, s, derivative):
    if mp != m:
        return 0.0j
    _check_spin(chif)
    sp = _splines(ellp, mp * p, nprime, s)
    index = ell - sp.l_min
    if index < 0:
        return 0.0j
    if index >= len(sp.mu):
        raise ValueError(
            f"Mixing of QNM ({ellp},{mp},{nprime}) into spherical mode l={ell} is beyond the qnm package's l_max."
        )
    value = _Splines._eval(sp.mu[index], chif, derivative)
    if p == -1:
        value = (-1) ** (ell + ellp) * np.conjugate(value)
    return value


def mu(ell: int, m: int, ellp: int, mp: int, nprime: int, p: int, chif, s: int = -2):
    r"""Spherical-spheroidal mixing coefficient :math:`\mu_{\ell m \ell' m' n'}(\chi_f)`.

    ``(ell, m)`` is the spherical-harmonic mode and ``(ellp, mp, nprime, p)`` the QNM.
    """
    return _mu(ell, m, ellp, mp, nprime, p, chif, s, False)


def dmu_dchi(ell: int, m: int, ellp: int, mp: int, nprime: int, p: int, chif, s: int = -2):
    """Derivative of :func:`mu` with respect to the remnant spin."""
    return _mu(ell, m, ellp, mp, nprime, p, chif, s, True)


def omega_horizon(chif, Mf=1.0):
    """Angular velocity of the Kerr horizon (useful for custom-frequency modes)."""
    chif = np.asarray(chif)
    return chif / (2 * Mf * (1 + np.sqrt(1 - chif**2)))


def omega_light_ring(m: int, chif, Mf=1.0):
    r"""Light-ring frequency :math:`m \Omega_{\rm LR} - i \lambda` of the prograde equatorial photon orbit, over ``Mf``.

    :math:`\Omega_{\rm LR}` is the orbital angular velocity and :math:`\lambda` the Lyapunov exponent (both in units of
    ``1 / Mf`` before the division), as in arXiv:2610.25176. Used for the Gaussian direct wave (see
    :func:`bayrnr.core.gdw_frequency`).
    """
    _check_spin(chif)
    a = np.asarray(chif, dtype=float)
    r = 2 * (1 + np.cos((2 / 3) * np.arccos(-a)))  # photon-orbit radius
    b = (-2 * a + r * np.sqrt(a**2 + r**2 - 2 * r)) / (r - 2)
    delta = r**2 - 2 * r + a**2
    rpp = 2 * a**2 - 2 * b**2 + 12 * r**2
    dt_dsigma = (a**2 * r + 2 * a**2 - 2 * a * b + r**3) / (r * delta)
    return (m / (r**1.5 + a) - 1j * np.sqrt(rpp / (2 * r**4)) / dt_dsigma) / Mf


def domega_light_ring_dchi(m: int, chif, Mf=1.0, step=1e-6):
    """Derivative of :func:`omega_light_ring` with respect to the remnant spin (central difference; one-sided at 0)."""
    a = np.asarray(chif, dtype=float)
    lo = np.maximum(a - step, 0.0)
    hi = a + step
    return (omega_light_ring(m, hi, Mf) - omega_light_ring(m, lo, Mf)) / (hi - lo)
