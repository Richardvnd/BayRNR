"""Train your own GP noise model from numerical-relativity residuals (Sec. IV of arXiv:2510.11783).

Typical workflow::

    residuals = {sim: get_residuals(hi_res[sim], lo_res[sim]) for sim in sims}
    raw = {sim: initial_kernel_parameters(residuals[sim], Mf[sim], chif[sim]) for sim in sims}
    hyper = train_hyperparameters(residuals, raw, kernel="GP")
    noise = GPNoise(apply_hyperparameters(raw["0001"], hyper["hyperparameters"]), kernel="GP")

or, for a new simulation with the paper's pooled hyperparameters, simply ``bayrnr.noise.cce_gp(hi, lo)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import scipy.fft
from jax.scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from .kernels import KERNELS, covariance_matrix
from .noise import apply_hyperparameters, initial_kernel_parameters
from .waveform import Waveform, as_waveform

__all__ = [
    "get_time_shift",
    "get_residuals",
    "initial_kernel_parameters",
    "apply_hyperparameters",
    "gp_log_likelihood",
    "complex_log_likelihood",
    "train_hyperparameters",
    "gaussian_js_divergence",
    "DEFAULT_TRAINING",
]

#: Settings used in the paper.
DEFAULT_TRAINING = {
    "GP": {"window": (20.0, 80.0), "initial": {"sigma_max": 5.51806949954791, "period": 1.608138148779154},
           "bounds": {"sigma_max": (0.01, 50.0), "period": (0.1, 10.0)}},
    "WN": {"window": (0.0, 200.0), "initial": {"sigma_max": 0.291450707195285},
           "bounds": {"sigma_max": (0.01, 50.0)}},
    "GPCOS": {"window": (20.0, 80.0), "initial": {"sigma_max": 3.9, "period": 6.0},
              "bounds": {"sigma_max": (0.01, 50.0), "period": (0.1, 30.0)}},
    "GPROT": {"window": (20.0, 80.0), "initial": {"sigma_max": 4.8, "period": 2.6},
              "bounds": {"sigma_max": (0.01, 50.0), "period": (0.1, 30.0)}},
    "GPC": {"window": (20.0, 80.0),
            "initial": {"sigma_max": 5.51806949954791, "period": 1.608138148779154, "length_scale_2": 1.0,
                        "period_2": 1.608138148779154, "a": 0.5},
            "bounds": {"sigma_max": (0.01, 50.0), "period": (0.1, 10.0), "length_scale_2": (0.1, 10.0),
                       "period_2": (0.1, 10.0), "a": (0.0, 1.0)}},
}  # fmt: skip
_RULES = {
    "GP": {"sigma_max": "multiply", "period": "multiply"},
    "WN": {"sigma_max": "multiply"},
    "GPCOS": {"sigma_max": "multiply", "period": "multiply"},
    "GPROT": {"sigma_max": "multiply", "period": "multiply"},
    "GPC": {"sigma_max": "multiply", "period": "multiply", "length_scale_2": "multiply", "period_2": "multiply",
            "a": "replace"},
}  # fmt: skip

_MODE_FILTERS = {
    "PE": lambda lm: lm[1] >= 0 and lm[1] % 2 == 0,
    "P": lambda lm: lm[1] >= 0,
    "E": lambda lm: lm[1] % 2 == 0,
    "ALL": lambda lm: True,
}


def _taper(n, alpha):
    window = np.ones(n)
    k = int(alpha * n / 2)
    if k > 0:
        taper = 0.5 * (1 - np.cos(np.pi * np.arange(k) / k))
        window[:k] = taper
        window[-k:] = taper[::-1]
    return window


def get_time_shift(main: Waveform, lower: Waveform, modes=None, delta=1e-4, alpha=0.1, t_start=-100.0, t_end=100.0):
    """Time shift that best aligns ``lower`` with ``main``, from the peak of their FFT cross-correlation.

    The waveforms are tapered (Tukey, ``alpha``) on ``[t_start, t_end)`` and interpolated onto a grid of spacing
    ``delta``. Returns ``dt`` such that ``lower`` should be moved later by ``dt``.
    """
    main, lower = as_waveform(main), as_waveform(lower)
    modes = [lm for lm in (modes or main.spherical_modes) if lm in lower]
    m1 = (main.times >= t_start) & (main.times < t_end)
    m2 = (lower.times >= t_start) & (lower.times < t_end)
    t1, t2 = main.times[m1], lower.times[m2]
    w1, w2 = _taper(len(t1), alpha), _taper(len(t2), alpha)
    grid = np.arange(t1[0], t1[-1], delta)
    # Accumulate the cross-correlation one mode at a time to keep memory bounded on the fine grid.
    spectrum = np.zeros(len(grid), complex)
    for lm in modes:
        a = Waveform(t1, {lm: main[lm][m1] * w1}).interpolate(grid)[lm]
        b = Waveform(t2, {lm: lower[lm][m2] * w2}).interpolate(grid)[lm]
        spectrum += scipy.fft.fft(a, workers=-1) * np.conj(scipy.fft.fft(b, workers=-1))
    overlap = scipy.fft.ifft(spectrum, workers=-1)
    shift = int(np.argmax(np.abs(overlap)))
    if shift > len(grid) // 2:
        shift -= len(grid)
    return shift * delta


def get_residuals(main, lower, t_start: float = -10.0, t_end: float = 300.0, dt: float = 0.1, align_modes=None,
                  **shift_kwargs) -> Waveform:  # fmt: skip
    """Residual ``main - lower`` between two resolutions on a uniform grid ``[t_start, t_end)`` with spacing ``dt``.

    ``lower`` is first aligned in time with :func:`get_time_shift`. Both inputs should have t = 0 at the peak.
    """
    main, lower = as_waveform(main), as_waveform(lower)
    shift = get_time_shift(main, lower, modes=align_modes, **shift_kwargs)
    lower = lower.shifted(-shift)
    grid = np.arange(t_start, t_end, dt)
    modes = [lm for lm in main.spherical_modes if lm in lower]
    a = main.select(modes).interpolate(grid)
    b = lower.select(modes).interpolate(grid)
    return Waveform(grid, {lm: a[lm] - b[lm] for lm in modes}, Mf=main.Mf, chif=main.chif, kind=main.kind,
                    metadata={"time_shift": shift})  # fmt: skip


def gp_log_likelihood(K, f):
    """Log-likelihood of a real residual ``f`` under a zero-mean Gaussian with covariance ``K``."""
    L = cholesky(K, lower=True)
    alpha = cho_solve((L, True), f)
    return -0.5 * (f @ alpha + 2 * jnp.sum(jnp.log(jnp.diag(L))) + f.shape[0] * jnp.log(2 * jnp.pi))


def complex_log_likelihood(K, r):
    """Log-likelihood of a complex residual ``r`` with ``E[r r^H] = 2K`` (circular; K real or Hermitian).

    For real K this equals ``gp_log_likelihood(K, r.real) + gp_log_likelihood(K, r.imag)``.
    """
    L = cholesky(K, lower=True)
    z = solve_triangular(L, r.astype(L.dtype if jnp.iscomplexobj(L) else r.dtype), lower=True)
    logdet = 2 * jnp.sum(jnp.log(jnp.real(jnp.diag(L))))
    return -0.5 * jnp.sum(jnp.abs(z) ** 2) - logdet - r.shape[0] * jnp.log(2 * jnp.pi)


def train_hyperparameters(
    residuals: dict,
    raw_params: dict,
    kernel: str = "GP",
    rules: dict | None = None,
    initial: dict | None = None,
    bounds: dict | None = None,
    window=None,
    training_modes=None,
    mode_rules: dict | None = None,
    regularization: float = 1e2,
):
    """Learn pooled kernel hyperparameters by maximising the GP likelihood of the residuals (Eq. 14).

    Parameters
    ----------
    residuals : dict
        ``{sim_id: Waveform}`` residuals between resolutions (see :func:`get_residuals`).
    raw_params : dict
        ``{sim_id: {(l, m): params}}`` from :func:`initial_kernel_parameters`.
    kernel : {"GP", "WN", "GPc", "GPcos", "GProt"}
    rules, initial, bounds : dict, optional
        How each hyperparameter modifies the per-mode parameters, its starting value and its range
        (defaults: the paper's settings, :data:`DEFAULT_TRAINING`).
    window : (float, float), optional
        Training time range (default: 20-80 for GP kernels, 0-200 for white noise).
    training_modes : list, optional
        Spherical modes to train on (default: the paper's (2,±2), (2,±1), (3,±3), (3,±2), (4,±4)).
    mode_rules : dict, optional
        ``{sim_id: "PE" | "P" | "E" | "ALL"}``: which of the training modes to use for each simulation (positive m
        only / even m only / both / all). Positive-m-only modes are counted twice to stand in for their m < 0
        partners. Default "ALL".

    Returns
    -------
    dict with ``hyperparameters`` (``{"rules", "values"}``, ready for :func:`apply_hyperparameters`),
    ``log_likelihood`` and the scipy ``result``.
    """
    name = kernel.upper()
    defaults = DEFAULT_TRAINING[name]
    rules = rules or _RULES[name]
    initial = {**defaults["initial"], **(initial or {})}
    bounds = {**defaults["bounds"], **(bounds or {})}
    window = window or defaults["window"]
    keys = list(rules)
    if training_modes is None:
        training_modes = [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (2, -2), (2, -1), (3, -3), (3, -2), (4, -4)]
    mode_rules = mode_rules or {sim: "ALL" for sim in residuals}
    kernel_fn = KERNELS[name]

    # Pre-slice the training data.
    blocks = []
    for sim, rule in mode_rules.items():
        res = as_waveform(residuals[sim])
        mask = (res.times >= window[0]) & (res.times < window[1])
        t = jnp.asarray(res.times[mask])
        weight = 2.0 if rule in ("P", "PE") else 1.0
        for lm in training_modes:
            if lm in res and _MODE_FILTERS[rule](lm):
                f = res[lm][mask]
                blocks.append((t, raw_params[sim][lm], jnp.asarray(f.real), jnp.asarray(f.imag), weight))

    @jax.jit
    def mode_ll(values, t, params, fr, fi):
        p = dict(params)
        for k, key in enumerate(keys):
            rule = rules[key]
            if rule == "multiply":
                p[key] = params[key] * values[k]
            elif rule == "sum":
                p[key] = params[key] + values[k]
            else:
                p[key] = values[k]
        K = covariance_matrix(t, p, kernel_fn, regularization)
        if jnp.iscomplexobj(K):
            return complex_log_likelihood(K, fr + 1j * fi)
        return gp_log_likelihood(K, fr) + gp_log_likelihood(K, fi)

    def negative_ll(x):
        values = jnp.asarray(x)
        total = 0.0
        for t, params, fr, fi, weight in blocks:
            total += weight * float(mode_ll(values, t, params, fr, fi))
        return -total if np.isfinite(total) else np.inf

    result = minimize(
        negative_ll,
        [initial[k] for k in keys],
        method="Nelder-Mead",
        bounds=[bounds[k] for k in keys],
    )
    return {
        "hyperparameters": {"rules": dict(rules), "values": dict(zip(keys, map(float, result.x)))},
        "log_likelihood": -float(result.fun),
        "result": result,
    }


def gaussian_js_divergence(K1, K2) -> float:
    """Symmetrised KL divergence (in nats) between zero-mean Gaussians with covariances ``K1`` and ``K2``."""

    def kl(p, q):
        n = p.shape[0]
        return 0.5 * (np.trace(np.linalg.solve(q, p)) - n + np.linalg.slogdet(q)[1] - np.linalg.slogdet(p)[1])

    K1, K2 = np.asarray(K1), np.asarray(K2)
    return 0.5 * kl(K1, K2) + 0.5 * kl(K2, K1)
