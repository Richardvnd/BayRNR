"""Shared machinery for the fitting functions."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from tqdm.auto import tqdm

from .. import core
from ..mixing import resolve_mixing
from ..modes import parse_spherical_mode
from ..noise import WhiteNoise, as_noise
from ..waveform import as_waveform

logger = logging.getLogger("bayrnr")


@dataclass
class Inputs:
    waveform: object
    spherical_modes: list
    Mf: float
    chif: float
    t_peak: float = 0.0


def resolve_inputs(data, times, Mf, chif, kind, spherical_modes, t_peak=0.0) -> Inputs:
    """Convert the user's data into a Waveform and fill in defaults, with helpful errors."""
    if spherical_modes is not None:
        if isinstance(spherical_modes, tuple) and len(spherical_modes) == 2 and isinstance(spherical_modes[0], int):
            spherical_modes = [spherical_modes]
        spherical_modes = [parse_spherical_mode(lm) for lm in spherical_modes]
    # For a plain array of data, spherical_modes labels its rows.
    wf = as_waveform(data, times=times, modes=spherical_modes, kind=kind)
    Mf = wf.Mf if Mf is None else float(Mf)
    chif = wf.chif if chif is None else float(np.linalg.norm(np.atleast_1d(chif)))
    if Mf is None or chif is None:
        raise ValueError(
            "The remnant mass and spin are needed: pass Mf=... and chif=... (or attach them to the waveform, "
            "e.g. bayrnr.Waveform(times, modes, Mf=..., chif=...))."
        )
    if spherical_modes is None:
        spherical_modes = wf.spherical_modes
    missing = [lm for lm in spherical_modes if lm not in wf]
    if missing:
        raise KeyError(f"Spherical modes {missing} are not in the data (available: {wf.spherical_modes}).")
    return Inputs(wf, spherical_modes, Mf, chif, float(t_peak))


def check_mixing(mixing, modes):
    """Resolve ``mixing`` (``None`` means the package default, see :func:`bayrnr.set_mixing`) and validate it."""
    return resolve_mixing(mixing, modes)


def t0_list(t0):
    """Return (list of start times, whether a single value was given)."""
    if np.ndim(t0) == 0:
        return [float(t0)], True
    return [float(t) for t in np.asarray(t0)], False


def progress(iterable, show, desc):
    return tqdm(iterable, desc=desc) if show and len(iterable) > 1 else iterable


# ----------------------------------------------------------------------------------------------------------------------
# Windows, noise and the linear posterior
# ----------------------------------------------------------------------------------------------------------------------


def residual_white_noise(inputs, terms, t0, T, t0_method):
    """White noise with per-mode variance estimated from the residual of a least-squares fit."""
    unit = core.make_window(inputs.waveform, inputs.spherical_modes, t0, T, t0_method, WhiteNoise(1.0),
                            inputs.t_peak)  # fmt: skip
    B0, _, _ = core.bases(unit, terms)
    C = core.least_squares_amplitudes(B0, unit.data)
    r = np.asarray(unit.data) - np.einsum("p,spn->sn", C, np.asarray(B0))
    # Re and Im are modelled as independent with this variance, so E|r|^2 = 2 var.
    var = np.mean(np.abs(r) ** 2, axis=1) / 2
    var = np.maximum(var, np.finfo(float).tiny)
    return WhiteNoise({lm: v for lm, v in zip(inputs.spherical_modes, var)})


def window_for(inputs, terms, t0, T, t0_method, K):
    """Analysis window and noise model; with ``K="residual"`` the noise comes from a least-squares fit of ``terms``."""
    noise_model = (
        residual_white_noise(inputs, terms, t0, T, t0_method) if isinstance(K, str) and K == "residual" else as_noise(K)
    )
    window = core.make_window(inputs.waveform, inputs.spherical_modes, t0, T, t0_method, noise_model, inputs.t_peak)
    return window, noise_model


@dataclass
class Linear:
    """Everything needed to describe the Gaussian posterior of the linearised model on one window."""

    terms: core.Terms
    window: core.Window
    include_chif: bool
    include_Mf: bool
    C_ref: np.ndarray
    theta_ref: jnp.ndarray
    H: jnp.ndarray  # reference model (S, N)
    M: jnp.ndarray  # model matrix (S, N, Q)
    WM: jnp.ndarray  # whitened model matrix
    wr: jnp.ndarray  # whitened residual of the reference model
    F: jnp.ndarray
    b: jnp.ndarray
    mean: jnp.ndarray
    cov: jnp.ndarray


def hidden_modes(terms) -> list:
    """Modes of ``terms`` that do not appear in any fitted spherical mode (all mixing coefficients zero).

    Their amplitudes are unconstrained, which would make the Fisher matrix singular (e.g. a quadratic QNM
    (2,2,0,+)x(2,1,0,+), which lives in m = 3, fitted to (2,2) and (3,2) only).
    """
    return [m for p, (m, tgt) in enumerate(zip(terms.modes, terms.targets))
            if tgt is None and not np.any(terms.mu[:, p] != 0)]  # fmt: skip


def check_visible(terms, spherical_modes):
    hidden = hidden_modes(terms)
    if hidden:
        raise ValueError(
            f"Modes {[str(m) for m in hidden]} do not appear in any of the fitted spherical modes {spherical_modes} "
            "(their mixing coefficients are all zero), so their amplitudes cannot be measured. Add the spherical "
            "mode they belong to (for a QNM, one with the same m) or remove them."
        )


def linear_posterior(window, terms, include_chif, include_Mf, B=None, W=None, Wd=None) -> Linear:
    """Gaussian posterior of the linearised model. ``B``/``W`` (bases, whitened bases) can be passed to reuse them."""
    if include_Mf and np.any(core.gdw_rate(terms)):
        raise NotImplementedError("GDW terms are not yet linearised in Mf; fit with include_Mf=False.")
    if B is None:
        B = core.bases(window, terms)
    if W is None:
        W = tuple(window.whiten_bases(x) for x in B)
    if Wd is None:
        Wd = window.whiten(window.data)
    C_ref = core.least_squares_amplitudes(B[0], window.data)
    theta_ref = jnp.asarray(core.reference_params(C_ref, terms.chif, terms.Mf, include_chif, include_Mf))
    C_ref_j = jnp.asarray(C_ref)
    dwc, dwm = jnp.asarray(terms.domega_dchi), jnp.asarray(terms.domega_dM)
    H, M = core.assemble(*B, C_ref_j, dwc, dwm, include_chif, include_Mf)
    WH, WM = core.assemble(*W, C_ref_j, dwc, dwm, include_chif, include_Mf)
    wr = Wd - WH
    F, b = core.fisher_and_b(WM, wr, window.factor)
    mean, cov = core.gaussian_posterior(F, b, theta_ref)
    return Linear(terms, window, include_chif, include_Mf, C_ref, theta_ref, H, M, WM, wr, F, b, mean, cov)


def refine_remnant(inputs, modes, t0, T, t0_method, mixing, mapped=()):
    """Least-squares (mismatch-minimising) remnant mass and spin, used as the linearisation point if requested."""
    window = core.make_window(inputs.waveform, inputs.spherical_modes, t0, T, t0_method, WhiteNoise(1.0),
                              inputs.t_peak)  # fmt: skip
    data = np.asarray(window.data)

    def mismatch(x):
        chif, Mf = x
        if not (0 <= chif < 0.999 and Mf > 0):
            return 1.0
        terms = core.build_terms(modes, inputs.spherical_modes, chif, Mf, mixing, mapped, derivatives=False)
        B0 = np.asarray(core.bases(window, terms)[0])
        C = core.least_squares_amplitudes(B0, data)
        model = np.einsum("p,spn->sn", C, B0)
        num = np.abs(np.vdot(model, data))
        return 1 - num / np.sqrt(np.vdot(model, model).real * np.vdot(data, data).real)

    result = minimize(
        mismatch,
        x0=[inputs.chif, inputs.Mf],
        method="Nelder-Mead",
        bounds=[(0.0, 0.99), (0.5 * inputs.Mf, 1.5 * inputs.Mf)],
    )
    logger.info("refined remnant: chif=%.6f Mf=%.6f (mismatch %.3e)", result.x[0], result.x[1], result.fun)
    return float(result.x[0]), float(result.x[1])


def key_for(seed, i):
    return jax.random.fold_in(jax.random.key(seed), i)


__all__ = [
    "Inputs",
    "resolve_inputs",
    "check_mixing",
    "t0_list",
    "progress",
    "window_for",
    "linear_posterior",
    "hidden_modes",
    "check_visible",
    "refine_remnant",
    "key_for",
]
