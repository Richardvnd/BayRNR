"""Least-squares QNM fits, written in JAX and vectorised over start times and parameter grids.

These reproduce the least-squares tools of ``qnmfits`` (same window conventions, amplitudes, mismatch definition and
output keys) but evaluate many fits at once: every start time of a sweep, or every point of a mass-spin or
complex-frequency grid, is solved in a single batched call.

BayRNR interface (data in any format accepted by :func:`bayrnr.as_waveform`)::

    res = bayrnr.ls.fit(wf, modes, t0=17)                           # dict-like result, qnmfits keys
    mm = bayrnr.ls.mismatch_t0(wf, modes, t0=np.arange(0, 40, 0.5))
    grid = bayrnr.ls.mismatch_grid(wf, modes, t0=17, Mf=Mf_array, chif=chif_array)
    eps, Mf_best, chif_best = bayrnr.ls.remnant_fit(wf, modes, t0=17)
    ff = bayrnr.ls.freefrequency(wf, [(2, 2, 0, 1)], t0=np.arange(0, 40, 0.5), modes=fixed)

Drop-in replacements for the ``qnmfits`` functions of the same name (same arguments and return values):
:func:`ringdown`, :func:`mismatch`, :func:`multimode_mismatch`, :func:`ringdown_fit`,
:func:`multimode_ringdown_fit`, :func:`mismatch_t0_array`, :func:`mismatch_M_chi_grid`, :func:`calculate_epsilon`,
:func:`mismatch_omega_grid` and :func:`free_frequency_fit`.

Conventions (as in ``qnmfits``): the default ``t0_method="geq"`` keeps the samples with ``t0 <= t < t0 + T``;
``"closest"`` runs from the sample nearest ``t0`` up to (not including) the sample nearest ``t0 + T``. The mismatch
is ``1 - Re<a|b> / sqrt(<a|a><b|b>)`` with the inner product integrated over time with the trapezium rule (note that
:func:`bayrnr.mismatch` instead uses ``|<a|b>|`` and a plain sum). Mixing coefficients of nonlinear QNMs follow the
``mixing`` prescription (see :mod:`bayrnr.mixing`).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from . import core
from .mixing import get_mixing
from .modes import parse_mode, parse_modes, parse_spherical_mode
from .noise import as_noise
from .waveform import Waveform, as_waveform

__all__ = [
    "LSResult",
    "fit",
    "mismatch_t0",
    "mismatch_grid",
    "remnant_fit",
    "freefrequency",
    "frequency_grid",
    "ringdown",
    "mismatch",
    "multimode_mismatch",
    "ringdown_fit",
    "multimode_ringdown_fit",
    "mismatch_t0_array",
    "mismatch_M_chi_grid",
    "calculate_epsilon",
    "mismatch_omega_grid",
    "free_frequency_fit",
]

#: Rough memory budget (bytes) for one batch of design matrices; larger sweeps are split into chunks.
BATCH_BYTES = 2**29


class LSResult(dict):
    """Result of a least-squares fit: a dict with the ``qnmfits`` keys, whose entries are also attributes.

    Keys: ``residual``, ``mismatch``, ``C``, ``weighted_C`` (multimode fits), ``data``, ``model``, ``model_times``,
    ``t0``, ``modes``, ``mode_labels``, ``frequencies``; BayRNR adds ``T``, ``spherical_modes`` and ``rank``.
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __repr__(self):
        return f"<LSResult t0={self['t0']:g} mismatch={self['mismatch']:.3e} modes={self['mode_labels']}>"


# ----------------------------------------------------------------------------------------------------------------------
# Batched kernel
# ----------------------------------------------------------------------------------------------------------------------


def _lstsq_svd(A, y):
    """Minimum-norm least squares for a batch, as ``numpy.linalg.lstsq(rcond=None)``. A (B, M, P), y (B, M)."""
    U, s, Vh = jnp.linalg.svd(A, full_matrices=False)
    keep = s > jnp.finfo(s.dtype).eps * max(A.shape[-2:]) * s[..., :1]
    s_inv = jnp.where(keep, 1 / jnp.where(keep, s, 1.0), 0.0)
    C = jnp.einsum("bqp,bq->bp", jnp.conj(Vh), s_inv * jnp.einsum("bmq,bm->bq", jnp.conj(U), y))
    return C, jnp.sum(keep, axis=-1)


def _cholqr_step(A, shift=None):
    """One Cholesky-QR step A = Q R (R upper triangular). Returns (Q, R^{-1}).

    Q is formed with the explicit inverse of the small (P, P) factor: a matrix product, much faster than a
    triangular solve against the tall matrix, and the following steps restore orthogonality to working precision.
    """
    G = jnp.einsum("bmp,bmq->bpq", jnp.conj(A), A)
    if shift is not None:
        G = G + shift[:, None, None] * jnp.eye(G.shape[-1])
    L = jnp.linalg.cholesky(G)
    eye = jnp.broadcast_to(jnp.eye(G.shape[-1], dtype=G.dtype), G.shape)
    R_inv = jnp.conj(jnp.swapaxes(jax.scipy.linalg.solve_triangular(L, eye, lower=True), -1, -2))
    return A @ R_inv, R_inv


def _lstsq(A, y):
    """Batched least squares via shifted Cholesky-QR3 (Fukaya et al. 2020), stable up to cond(A) ~ 1e15.

    Built from Gram matrices and small (P, P) factors, this is several times faster than an SVD for tall, narrow
    design matrices. Batch members where it breaks down (near rank-deficient design matrices) are re-solved with the
    minimum-norm SVD solution, so the result always equals ``numpy.linalg.lstsq``. Returns (C, rank).
    """
    M, P = A.shape[-2:]
    norm2 = jnp.sum(jnp.abs(A) ** 2, axis=(-2, -1))
    shift = 11 * (M * P + P * (P + 1)) * jnp.finfo(norm2.dtype).eps * norm2
    Q, R1_inv = _cholqr_step(A, shift)
    Q, R2_inv = _cholqr_step(Q)
    Q, R3_inv = _cholqr_step(Q)
    R_inv = R1_inv @ R2_inv @ R3_inv
    C = jnp.einsum("bpq,bmq,bm->bp", R_inv, jnp.conj(Q), y)
    # The shift keeps the factorisation finite even for (numerically) rank-deficient A; detect those from R.
    d = 1 / jnp.abs(jnp.diagonal(R_inv, axis1=-2, axis2=-1))
    ok = jnp.all(jnp.isfinite(C), axis=-1) & (jnp.min(d, -1) > 10 * jnp.finfo(d.dtype).eps * max(M, P) * jnp.max(d, -1))
    C, rank = jax.lax.cond(jnp.all(ok), lambda: (C, jnp.full(C.shape[0], P)), lambda: _fallback(A, y, C, ok))
    return C, rank


def _fallback(A, y, C, ok):
    C_svd, rank = _lstsq_svd(A, y)
    return jnp.where(ok[:, None], C, C_svd), jnp.where(ok, A.shape[-1], rank)


def _trapz_mismatch(a, b, w):
    """qnmfits mismatch ``1 - Re<a|b> / sqrt(<a|a><b|b>)`` with trapezium weights w (..., N); a, b (..., S, N)."""
    w = w[..., None, :]
    num = jnp.real(jnp.sum(w * a * jnp.conj(b), axis=(-2, -1)))
    na = jnp.sum(w * jnp.abs(a) ** 2, axis=(-2, -1))
    nb = jnp.sum(w * jnp.abs(b) ** 2, axis=(-2, -1))
    return 1 - num / jnp.sqrt(na * nb)


@partial(jax.jit, static_argnames=("full",))
def _fit_batch(omega, mu, t, y, w, valid, full=True):
    """Least-squares fits of a batch of windows/models.

    omega (B|1, P), mu (B|1, S, P), t (B, N) model times, y (B, S, N) data (zero-padded), w (B, N) trapezium
    weights, valid (B, N) mask of real samples. Returns amplitudes, model, residual, mismatch and rank.
    """
    E = jnp.exp(-1j * t[:, :, None] * omega[:, None, :]) * valid[:, :, None]
    A = mu[:, :, None, :] * E[:, None]  # (B, S, N, P)
    B, S, N, P = A.shape
    C, rank = _lstsq(A.reshape(B, S * N, P), y.reshape(B, S * N))
    model = jnp.einsum("bsnp,bp->bsn", A, C)
    res = jnp.sum(jnp.abs(y - model) ** 2, axis=(1, 2))
    mm = _trapz_mismatch(model, y, w)
    if full:
        return C, model, res, mm, rank
    return mm


def _run_batched(omega, mu, t, y, w, valid, full=True):
    """Apply :func:`_fit_batch` in chunks that fit in memory (padding the last chunk to avoid recompiling)."""
    B, S, N = y.shape
    P = omega.shape[-1]
    size = int(max(1, min(B, BATCH_BYTES // (16 * 4 * S * N * max(P, 1)))))
    outs = []
    for i in range(0, B, size):
        sl = slice(i, i + size)
        parts = [omega[sl] if omega.shape[0] > 1 else omega, mu[sl] if mu.shape[0] > 1 else mu, t[sl], y[sl],
                 w[sl], valid[sl]]  # fmt: skip
        n = parts[2].shape[0]
        if n < size and B > size:
            parts = [p if p.shape[0] == 1 and k < 2 else np.concatenate([p, np.repeat(p[-1:], size - n, 0)])
                     for k, p in enumerate(parts)]  # fmt: skip
        out = _fit_batch(*parts, full=full)
        outs.append(jax.tree_util.tree_map(lambda x, n=n: np.asarray(x)[:n], out))
    if full:
        return tuple(np.concatenate([o[k] for o in outs]) for k in range(5))
    return np.concatenate(outs)


def _sweep(omega, mu, win, full=True):
    """Fits for many start times at once, using the shift structure of a uniformly sampled time grid.

    On a uniform grid the design matrix of every window equals that of a reference window with its columns rescaled
    by ``exp(-i w (t_start - t0))``, so one pseudo-inverse per window length solves every start time with a single
    matrix product (the solution is that of the unscaled problem, rescaled). Returns None if the grid is not uniform.
    """
    tau = win.times - win.times[:, :1]
    ref = tau[int(np.argmax(win.n))]
    scale = max(float(np.max(np.abs(tau))), 1.0)
    if not np.all(np.abs(tau - ref)[win.valid] <= 1e-12 * scale):
        return None
    B, S, _ = win.y.shape
    P = len(omega)
    C = np.zeros((B, P), complex)
    model = np.zeros(win.y.shape, complex)
    res, mm, rank = np.zeros(B), np.zeros(B), np.zeros(B, int)
    for n in np.unique(win.n):
        bs = np.flatnonzero(win.n == n)
        A = mu[:, None, :] * np.exp(-1j * ref[:n, None] * omega[None, :])[None]  # (S, n, P)
        U, sv, Vh = np.linalg.svd(A.reshape(S * n, P), full_matrices=False)
        keep = sv > np.finfo(float).eps * max(S * n, P) * sv[0] if P else sv > 0
        y = win.y[bs, :, :n].reshape(len(bs), S * n)
        proj = y @ np.conj(U[:, keep])
        Cp = (proj / sv[keep]) @ np.conj(Vh[keep])
        m = (proj @ U[:, keep].T).reshape(len(bs), S, n)
        w = win.w[bs, None, :n]
        num = np.real(np.sum(w * m * np.conj(win.y[bs, :, :n]), axis=(1, 2)))
        den = np.sqrt(np.sum(w * np.abs(m) ** 2, axis=(1, 2)) * np.sum(w * np.abs(win.y[bs, :, :n]) ** 2, axis=(1, 2)))
        mm[bs] = 1 - num / den
        if full:
            delta = win.times[bs, 0] - win.t0[bs]
            C[bs] = Cp * np.exp(1j * omega[None, :] * delta[:, None])
            model[bs, :, :n] = m
            res[bs] = np.sum(np.abs(win.y[bs, :, :n] - m) ** 2, axis=(1, 2))
            rank[bs] = int(np.sum(keep))
    return (C, model, res, mm, rank) if full else mm


# ----------------------------------------------------------------------------------------------------------------------
# Windows and models
# ----------------------------------------------------------------------------------------------------------------------


def _closest(times, x):
    """``argmin((times - x)**2)`` for each x (first index on ties), without forming the full distance matrix."""
    i = np.clip(np.searchsorted(times, x), 1, len(times) - 1)
    lo = (times[i - 1] - x) ** 2 <= (times[i] - x) ** 2
    return np.where(lo, i - 1, i)


def _window_indices(times, t0, T, t0_method):
    t0, T = np.broadcast_arrays(np.asarray(t0, float), np.asarray(T, float))
    if t0_method == "geq":
        start = np.searchsorted(times, t0, side="left")
        stop = np.searchsorted(times, t0 + T, side="left")
    elif t0_method == "closest":
        start, stop = _closest(times, t0), _closest(times, t0 + T)
    else:
        raise ValueError(f"t0_method must be 'geq' or 'closest' (got {t0_method!r}).")
    n = stop - start
    if np.any(n < 1):
        bad = t0[n < 1][0]
        raise ValueError(f"The window starting at t0={bad:g} contains no samples (data span "
                         f"[{times[0]:.4g}, {times[-1]:.4g}]).")  # fmt: skip
    return start, n


def _trapz_weights(t, valid):
    dt = np.diff(t, axis=-1) * (valid[..., 1:] & valid[..., :-1])
    w = np.zeros_like(t)
    w[..., :-1] += dt / 2
    w[..., 1:] += dt / 2
    return w


class _Windows:
    """Zero-padded analysis windows for many start times: arrays of shape (B, N) / (B, S, N)."""

    def __init__(self, times, data, t0, T, t0_method):
        t0 = np.atleast_1d(np.asarray(t0, float))
        start, n = _window_indices(times, t0, T, t0_method)
        k = np.arange(n.max())
        self.valid = k < n[:, None]
        idx = np.where(self.valid, start[:, None] + k, (start + n - 1)[:, None])
        self.times = times[idx]
        self.t = self.times - t0[:, None]
        self.y = np.moveaxis(data[:, idx], 0, 1) * self.valid[:, None, :]
        self.w = _trapz_weights(self.times, self.valid)
        self.t0, self.n, self.index = t0, n, idx

    def __len__(self):
        return len(self.t0)

    def subset(self, b):
        """The windows ``b`` (a slice or index array) as a new :class:`_Windows`."""
        new = object.__new__(_Windows)
        new.__dict__ = {k: v[b] for k, v in self.__dict__.items()}
        return new


def _resolve(data, times, spherical_modes, Mf, chif, need_remnant=True):
    if spherical_modes is not None:
        if isinstance(spherical_modes, tuple) and len(spherical_modes) == 2 and isinstance(spherical_modes[0], int):
            spherical_modes = [spherical_modes]
        spherical_modes = [parse_spherical_mode(lm) for lm in spherical_modes]
    wf = as_waveform(data, times=times, modes=spherical_modes)
    sph = wf.spherical_modes if spherical_modes is None else spherical_modes
    Mf = wf.Mf if Mf is None else Mf
    chif = wf.chif if chif is None else chif
    if need_remnant and (Mf is None or chif is None):
        raise ValueError("Pass Mf=... and chif=... (or attach them to the waveform).")
    if need_remnant and (np.ndim(Mf) or np.ndim(chif)):
        raise ValueError("Mf and chif must be numbers (time-dependent remnant properties are not supported).")
    return wf, sph, (None if Mf is None else float(Mf)), (None if chif is None else float(chif))


def _model_terms(modes, spherical_modes, chif, Mf, mixing):
    """(omega (P,), mu (S, P)); ``mixing=None`` means no mixing (mu = 1), as in qnmfits' single-mode fits, and
    ``"default"`` the package-wide prescription (:func:`bayrnr.set_mixing`)."""
    if any(m.kind == "gdw" for m in modes):
        raise NotImplementedError("GDW terms are not supported by bayrnr.ls yet; use bayrnr.fit.")
    if mixing == "default":
        mixing = get_mixing()
    if not modes:
        return np.zeros(0, complex), np.zeros((len(spherical_modes), 0), complex)
    if mixing is None:
        omega = np.array([core.mode_frequency(m, chif, Mf)[0] for m in modes], complex)
        return omega, np.ones((len(spherical_modes), len(modes)), complex)
    terms = core.build_terms(modes, spherical_modes, chif, Mf, mixing, derivatives=False)
    return terms.omega, terms.mu


def _labels(modes):
    return [m.label for m in modes], [str(m.label) for m in modes]


def _result(win, b, sph, labels, names, omega, mu, C, model, res, mm, rank, T, mixed):
    """LSResult for window ``b`` from that window's amplitudes, model, residual, mismatch and rank."""
    n = win.n[b]
    full_rank = rank == len(C) and len(sph) * n > len(C)
    out = LSResult(residual=np.array([res]) if full_rank else np.zeros(0), mismatch=float(mm), C=C)
    if mixed:
        out["weighted_C"] = {lm: mu[s] * C for s, lm in enumerate(sph)}
    out.update(
        data={lm: win.y[b, s, :n] for s, lm in enumerate(sph)},
        model={lm: model[s, :n] for s, lm in enumerate(sph)},
        model_times=win.times[b, :n],
        t0=float(win.t0[b]),
        modes=labels,
        mode_labels=names,
        frequencies=omega,
        T=float(np.broadcast_to(T, win.t0.shape)[b]),
        spherical_modes=list(sph),
        rank=int(rank),
    )
    return out


# ----------------------------------------------------------------------------------------------------------------------
# BayRNR interface
# ----------------------------------------------------------------------------------------------------------------------


def fit(data, modes, t0, T=100.0, *, Mf=None, chif=None, spherical_modes=None, times=None, K=None,
        t0_method: str = "geq", mixing: str | None = "default"):  # fmt: skip
    """Least-squares QNM fit, equivalent to ``qnmfits.multimode_ringdown_fit``, for one or many start times.

    Parameters
    ----------
    data
        Waveform in any format accepted by :func:`bayrnr.as_waveform`.
    modes : list
        Mode labels (see :mod:`bayrnr.modes`).
    t0 : float or array_like
        Start time(s); an array returns a list of results (all solved in one batched call).
    T : float or array_like
        Window duration(s).
    Mf, chif : float, optional
        Remnant mass and spin (default: from the waveform).
    spherical_modes : list, optional
        Spherical modes to fit jointly (default: all).
    K : optional
        Noise covariance for a weighted least-squares fit (anything accepted by :func:`bayrnr.noise.as_noise`).
        The mismatch is always the unweighted qnmfits one.
    t0_method : {"geq", "closest"}
    mixing : {"C", "BI", "BII", "D"} or None
        Mixing prescription for nonlinear QNMs (default: "C", or the one set with :func:`bayrnr.set_mixing`).
        ``None``: every mode enters every spherical mode with coefficient 1, as in ``qnmfits.ringdown_fit``.

    Returns
    -------
    LSResult or list of LSResult
    """
    wf, sph, Mf, chif = _resolve(data, times, spherical_modes, Mf, chif)
    parsed = parse_modes(modes)
    labels, names = _labels(parsed)
    omega, mu = _model_terms(parsed, sph, chif, Mf, mixing)
    win = _Windows(wf.times, wf.data_array(sph), t0, T, t0_method)
    if K is None:
        out = _sweep(omega, mu, win)
        if out is None:
            out = _run_batched(omega[None], mu[None], win.t, win.y, win.w, win.valid)
        C, model, res, mm, rank = out
    else:
        C, model, res, mm, rank = _weighted(win, omega, mu, as_noise(K), sph)
    out = [_result(win, b, sph, labels, names, omega, mu, C[b], model[b], res[b], mm[b], rank[b], T,
                   mixing is not None) for b in range(len(win))]  # fmt: skip
    return out[0] if np.ndim(t0) == 0 else out


def _weighted(win, omega, mu, noise, sph):
    """Noise-weighted fits, one window at a time (the covariance differs between windows)."""
    outs = []
    for b in range(len(win)):
        n = win.n[b]
        idx = win.index[b, :n]
        sl = slice(int(idx[0]), int(idx[-1]) + 1)
        cov = jnp.asarray(noise.covariance(win.times[b, :n], sph, sl))
        cov = cov.astype(jnp.complex128 if jnp.iscomplexobj(cov) else jnp.float64)
        E = np.exp(-1j * win.t[b, :n, None] * omega[None, :])
        A = mu[:, None, :] * E[None]
        y = win.y[b, :, :n]
        if noise.diagonal:
            scale = jnp.sqrt(jnp.broadcast_to(cov, y.shape))
            WA, Wy = A / scale[..., None], y / scale
        else:
            L = core._batched_cholesky(cov)
            WA = jax.vmap(lambda L_, a: jax.scipy.linalg.solve_triangular(L_, a, lower=True))(L, A)
            Wy = jax.vmap(lambda L_, a: jax.scipy.linalg.solve_triangular(L_, a, lower=True))(L, y)
        S, N, P = A.shape
        C, rank = _lstsq_svd(jnp.reshape(WA, (1, S * N, P)), jnp.reshape(Wy, (1, S * N)))
        model = np.zeros(win.y.shape[1:], complex)
        model[:, :n] = np.einsum("snp,p->sn", A, np.asarray(C[0]))
        res = float(jnp.sum(jnp.abs(Wy - jnp.einsum("snp,p->sn", WA, C[0])) ** 2))
        mm = float(_trapz_mismatch(model[:, :n], y, win.w[b, :n]))
        outs.append((np.asarray(C[0]), model, res, mm, int(rank[0])))
    return tuple(np.array([o[k] for o in outs]) for k in range(5))


def mismatch_t0(data, modes, t0, T=100.0, *, Mf=None, chif=None, spherical_modes=None, times=None,
                t0_method: str = "geq", mixing: str | None = "default") -> np.ndarray:  # fmt: skip
    """Mismatch of the least-squares fit for every start time in ``t0`` (``qnmfits.mismatch_t0_array``).

    ``T`` may be an array of the same length as ``t0``. Much faster than calling :func:`fit` repeatedly.
    """
    wf, sph, Mf, chif = _resolve(data, times, spherical_modes, Mf, chif)
    omega, mu = _model_terms(parse_modes(modes), sph, chif, Mf, mixing)
    win = _Windows(wf.times, wf.data_array(sph), np.atleast_1d(t0), T, t0_method)
    mm = _sweep(omega, mu, win, full=False)
    return mm if mm is not None else _run_batched(omega[None], mu[None], win.t, win.y, win.w, win.valid, full=False)


def mismatch_grid(data, modes, t0, Mf, chif, T=100.0, *, spherical_modes=None, times=None, t0_method: str = "geq",
                  mixing: str | None = "default") -> np.ndarray:  # fmt: skip
    """Mismatch on a grid of remnant masses and spins, shape ``(len(Mf), len(chif))`` (``mismatch_M_chi_grid``)."""
    wf, sph, _, _ = _resolve(data, times, spherical_modes, None, None, need_remnant=False)
    parsed = parse_modes(modes)
    Mf, chif = np.atleast_1d(np.asarray(Mf, float)), np.atleast_1d(np.asarray(chif, float))
    terms = [_model_terms(parsed, sph, c, 1.0, mixing) for c in chif]
    omega = np.array([w for w, _ in terms])  # (n_chif, P), at unit mass
    mu = np.array([m for _, m in terms])
    win = _Windows(wf.times, wf.data_array(sph), [t0], T, t0_method)
    G = len(Mf) * len(chif)
    omega_g = (omega[None] / Mf[:, None, None]).reshape(G, -1)
    mu_g = np.broadcast_to(mu[None], (len(Mf),) + mu.shape).reshape((G,) + mu.shape[1:])
    rep = [np.broadcast_to(x, (G,) + x.shape[1:]) for x in (win.t, win.y, win.w, win.valid)]
    return _run_batched(omega_g, mu_g, *rep, full=False).reshape(len(Mf), len(chif))


def frequency_grid(data, omega_re, omega_im, t0, T=100.0, *, modes=(), Mf=None, chif=None, spherical_modes=None,
                   times=None, t0_method: str = "geq", mixing: str | None = "default") -> np.ndarray:  # fmt: skip
    """Mismatch of fits with ``modes`` plus one free frequency, on a grid of complex frequencies.

    Returns shape ``(len(omega_im), len(omega_re))`` (as ``qnmfits.mismatch_omega_grid``). With several spherical
    modes the free term has an independent amplitude in each.
    """
    parsed = parse_modes(modes)
    wf, sph, Mf, chif = _resolve(data, times, spherical_modes, Mf, chif, need_remnant=bool(parsed))
    omega, mu = _model_terms(parsed, sph, chif, Mf, mixing)
    S = len(sph)
    re, im = np.asarray(omega_re, float), np.asarray(omega_im, float)
    free = (re[:, None] + 1j * im[None, :]).reshape(-1)  # re-major, as qnmfits
    G = len(free)
    omega_g = np.concatenate([np.broadcast_to(omega, (G, len(omega))), np.repeat(free[:, None], S, 1)], axis=1)
    mu_g = np.concatenate([mu, np.eye(S)], axis=1)[None]
    win = _Windows(wf.times, wf.data_array(sph), [t0], T, t0_method)
    rep = [np.broadcast_to(x, (G,) + x.shape[1:]) for x in (win.t, win.y, win.w, win.valid)]
    return _run_batched(omega_g, mu_g, *rep, full=False).reshape(len(re), len(im)).T


def remnant_fit(data, modes, t0, T=100.0, *, Mf=None, chif=None, spherical_modes=None, times=None,
                t0_method: str = "geq", mixing: str | None = "default", method: str = "Nelder-Mead"):  # fmt: skip
    """Remnant mass and spin minimising the mismatch, and their distance from the true values.

    Equivalent to ``qnmfits.calculate_epsilon``: starts from (and measures epsilon relative to) ``Mf``, ``chif``.

    Returns
    -------
    (epsilon, Mf_bestfit, chif_bestfit), or arrays of each for an array of start times.
    """
    wf, sph, Mf, chif = _resolve(data, times, spherical_modes, Mf, chif)
    parsed = parse_modes(modes)
    win = _Windows(wf.times, wf.data_array(sph), np.atleast_1d(t0), T, t0_method)
    out = []
    for b in range(len(win)):
        one = win.subset(slice(b, b + 1))

        def objective(x, one=one):
            c = min(max(x[1], 0.0), 0.99)
            omega, mu = _model_terms(parsed, sph, c, x[0], mixing)
            return float(_sweep(omega, mu, one, full=False)[0])

        r = minimize(objective, [Mf, chif], method=method, bounds=[(0, 1.5), (0, 0.99)],
                     options={"xatol": 1e-6, "disp": False} if method == "Nelder-Mead" else None)  # fmt: skip
        out.append((float(np.hypot(r.x[0] - Mf, r.x[1] - chif)), float(r.x[0]), float(r.x[1])))
    if np.ndim(t0) == 0:
        return out[0]
    return tuple(np.array(v) for v in zip(*out))


# ----------------------------------------------------------------------------------------------------------------------
# Free-frequency fits (variable projection)
# ----------------------------------------------------------------------------------------------------------------------


@jax.jit
def _projected_mismatch(x, A_fixed, G, col, t, valid, y, w):
    """Mismatch of the least-squares fit with free frequencies ``x = [Re w_0, Im w_0, ...]``.

    The amplitudes are eliminated analytically (variable projection): the model is the orthogonal projection of the
    data onto the span of the design matrix, computed with a (differentiable) QR decomposition.
    """
    omega = x[0::2] + 1j * x[1::2]
    A_free = G[:, None, :] * jnp.exp(-1j * t[:, None] * omega[col][None, :])[None]
    A = jnp.concatenate([A_fixed, A_free], axis=-1) * valid[None, :, None]
    S, N, P = A.shape
    Q, _ = jnp.linalg.qr(A.reshape(S * N, P))
    model = (Q @ (jnp.conj(Q).T @ y.reshape(-1))).reshape(S, N)
    return _trapz_mismatch(model, y, w)


@jax.jit
def _log_residual(x, A_fixed, G, col, t, valid, y, w):
    """Log of the relative residual norm ``sum w |y - P y|^2 / sum w |y|^2`` of the projected fit (see above).

    Used by the gradient-based optimisers in place of the mismatch: near the optimum the mismatch is ``1 - (a number
    close to 1)`` and loses about half the significant digits, which stalls trust-region methods, whereas the
    residual is formed explicitly and stays accurate.
    """
    omega = x[0::2] + 1j * x[1::2]
    A_free = G[:, None, :] * jnp.exp(-1j * t[:, None] * omega[col][None, :])[None]
    A = jnp.concatenate([A_fixed, A_free], axis=-1) * valid[None, :, None]
    S, N, P = A.shape
    Q, _ = jnp.linalg.qr(A.reshape(S * N, P))
    yv = y.reshape(-1)
    r = (yv - Q @ (jnp.conj(Q).T @ yv)).reshape(S, N)
    return jnp.log(jnp.sum(w * jnp.abs(r) ** 2) / jnp.sum(w * jnp.abs(y) ** 2))


_log_mm_grad = jax.jit(jax.value_and_grad(_log_residual))
_log_mm_hess = jax.jit(jax.hessian(_log_residual))


def freefrequency(data, free_modes, t0, T=100.0, *, modes=(), free_mixing: bool = False, Mf=None, chif=None,
                  spherical_modes=None, times=None, t0_method: str = "geq", mixing: str | None = "default",
                  method: str = "trust-exact", warm_start: bool = True, options=None):  # fmt: skip
    """Least-squares fit with any number of free complex frequencies, for one or many start times.

    The amplitudes are solved for exactly at every trial frequency (variable projection), so only the free
    frequencies are optimised, with exact JAX gradients and Hessians. The least-squares counterpart of
    :func:`bayrnr.freefrequency`.

    Parameters
    ----------
    free_modes : list
        One entry per free frequency: a QNM label (its Kerr frequency is the starting guess, and its mixing
        coefficients are used unless ``free_mixing``; the mode is removed from ``modes`` if present) or a complex
        starting guess (such terms have an independent amplitude in every spherical mode).
    t0 : float or array_like
        Start time(s). With ``warm_start`` each fit starts from the solution at the previous start time.
    modes : list
        Modes with fixed (Kerr) frequencies.
    free_mixing : bool
        Give every free term an independent complex amplitude in each spherical mode.
    method : str
        Any ``scipy.optimize.minimize`` method; the default uses the exact Hessian. ``"Nelder-Mead"`` reproduces
        ``qnmfits.free_frequency_fit``.

    Returns
    -------
    LSResult (or list), with the extra keys ``free_frequencies`` and ``success``.
    """
    entries = list(free_modes) if isinstance(free_modes, (list, np.ndarray)) else [free_modes]
    free_labels = [None if isinstance(e, (complex, float, np.number)) else parse_mode(e) for e in entries]
    fixed = [m for m in parse_modes(modes) if m.label not in {f.label for f in free_labels if f is not None}]
    wf, sph, Mf, chif = _resolve(data, times, spherical_modes, Mf, chif,
                                 need_remnant=bool(fixed) or any(f is not None for f in free_labels))  # fmt: skip
    S = len(sph)
    omega_fixed, mu_fixed = _model_terms(fixed, sph, chif, Mf, mixing)

    guesses, G_cols, col, names = [], [], [], []
    for k, (entry, label) in enumerate(zip(entries, free_labels)):
        if label is None:
            guesses.append(complex(entry))
        else:
            w0, mu0 = _model_terms([label], sph, chif, Mf, mixing)
            guesses.append(w0[0])
        if label is None or free_mixing:
            G_cols.append(np.eye(S))
            col += [k] * S
            name = "free" if label is None else f"free{label.label}"
            names += [name if S == 1 else f"{name}->{lm}" for lm in sph]
        else:
            G_cols.append(mu0)
            col.append(k)
            names.append(f"free{label.label}")
    G = np.concatenate(G_cols, axis=1)
    col = np.asarray(col)
    x = np.ravel(np.column_stack([np.real(guesses), np.imag(guesses)]))

    win = _Windows(wf.times, wf.data_array(sph), np.atleast_1d(t0), T, t0_method)
    out = []
    for b in range(len(win)):
        A_fixed = mu_fixed[:, None, :] * np.exp(-1j * win.t[b, :, None] * omega_fixed[None, :])[None]
        args = (A_fixed, G, col, win.t[b], win.valid[b], win.y[b], win.w[b])
        if method == "Nelder-Mead":
            r = minimize(lambda v, a=args: float(_projected_mismatch(v, *a)), x, method=method,
                         options={"xatol": 1e-8, "disp": False, **(options or {})})  # fmt: skip
        else:
            uses_hess = method in ("trust-exact", "trust-krylov", "trust-ncg", "Newton-CG", "dogleg")
            r = minimize(lambda v, a=args: tuple(np.asarray(o, float) for o in _log_mm_grad(v, *a)), x, jac=True,
                         hess=(lambda v, a=args: np.asarray(_log_mm_hess(v, *a))) if uses_hess else None,
                         method=method, options=options)  # fmt: skip
        free = r.x[0::2] + 1j * r.x[1::2]
        omega = np.concatenate([omega_fixed, free[col]])
        mu = np.concatenate([mu_fixed, G], axis=1)
        C, model, res, mm, rank = _run_batched(omega[None], mu[None], *(a[b : b + 1] for a in
                                               (win.t, win.y, win.w, win.valid)))  # fmt: skip
        labels = [m.label for m in fixed] + [None] * len(col)
        result = _result(win, b, sph, labels, [str(m.label) for m in fixed] + names, omega, mu, C[0], model[0],
                         res[0], mm[0], rank[0], T, True)  # fmt: skip
        result.update(free_frequencies=free, success=bool(r.success))
        out.append(result)
        if warm_start:
            x = r.x
    return out[0] if np.ndim(t0) == 0 else out


# ----------------------------------------------------------------------------------------------------------------------
# qnmfits-compatible interface
# ----------------------------------------------------------------------------------------------------------------------


def ringdown(time, start_time, complex_amplitudes, frequencies):
    """Sum of damped sinusoids ``sum_n C_n exp(-i w_n (t - t0))``, zero before ``start_time`` (as qnmfits)."""
    time = np.asarray(time, float)
    h = np.zeros(len(time), dtype=complex)
    mask = time >= start_time
    tt = time[mask] - start_time
    h[mask] = np.exp(-1j * np.outer(tt, frequencies)) @ np.asarray(complex_amplitudes)
    return h


def mismatch(times, wf_1, wf_2):
    """qnmfits mismatch ``1 - Re<wf_1|wf_2> / sqrt(<wf_1|wf_1><wf_2|wf_2>)`` (trapezium-rule inner product)."""
    w = _trapz_weights(np.asarray(times, float), np.ones(len(times), bool))
    return float(_trapz_mismatch(np.atleast_2d(wf_1), np.atleast_2d(wf_2), w))


def multimode_mismatch(times, wf_dict_1, wf_dict_2):
    """:func:`mismatch` summed over the keys of ``wf_dict_1``."""
    keys = list(wf_dict_1)
    return mismatch(times, np.array([wf_dict_1[k] for k in keys]), np.array([wf_dict_2[k] for k in keys]))


def _single(times, data):
    return Waveform(times, {(2, 2): data})


def ringdown_fit(times, data, modes, Mf, chif, t0, t0_method="geq", T=100):
    """Drop-in for ``qnmfits.ringdown_fit``: one complex data stream, no mode mixing."""
    r = fit(_single(times, data), modes, t0, T, Mf=Mf, chif=chif, t0_method=t0_method, mixing=None)
    for key in ("data", "model"):
        r[key] = r[key][(2, 2)]
    return r


def multimode_ringdown_fit(times, data_dict, modes, Mf, chif, t0, t0_method="geq", T=100, spherical_modes=None):
    """Drop-in for ``qnmfits.multimode_ringdown_fit``."""
    return fit(data_dict, modes, t0, T, Mf=Mf, chif=chif, times=times, spherical_modes=spherical_modes,
               t0_method=t0_method)  # fmt: skip


def _as_data(times, data, spherical_modes):
    if isinstance(data, dict):
        return as_waveform(data, times=times), spherical_modes, "C"
    return _single(times, data), None, None


def mismatch_t0_array(times, data, modes, Mf, chif, t0_array, t0_method="geq", T_array=100, spherical_modes=None):
    """Drop-in for ``qnmfits.mismatch_t0_array`` (constant Mf and chif only)."""
    wf, sph, mixing = _as_data(times, data, spherical_modes)
    return list(mismatch_t0(wf, modes, t0_array, T_array, Mf=Mf, chif=chif, spherical_modes=sph,
                            t0_method=t0_method, mixing=mixing))  # fmt: skip


def mismatch_M_chi_grid(times, data, modes, Mf_minmax, chif_minmax, t0, t0_method="geq", T=100, res=50,
                        spherical_modes=None):  # fmt: skip
    """Drop-in for ``qnmfits.mismatch_M_chi_grid``: shape ``(res, res)``, indexed ``[Mf, chif]``."""
    wf, sph, mixing = _as_data(times, data, spherical_modes)
    return mismatch_grid(wf, modes, t0, np.linspace(*Mf_minmax, res), np.linspace(*chif_minmax, res), T,
                         spherical_modes=sph, t0_method=t0_method, mixing=mixing)  # fmt: skip


def calculate_epsilon(times, data, modes, Mf, chif, t0, t0_method="geq", T=100, spherical_modes=None,
                      min_method="Nelder-Mead"):  # fmt: skip
    """Drop-in for ``qnmfits.calculate_epsilon``: returns ``(epsilon, Mf_bestfit, chif_bestfit)``."""
    wf, sph, mixing = _as_data(times, data, spherical_modes)
    return remnant_fit(wf, modes, t0, T, Mf=Mf, chif=chif, spherical_modes=sph, t0_method=t0_method, mixing=mixing,
                       method=min_method)  # fmt: skip


def mismatch_omega_grid(times, data, modes, Mf, chif, re_minmax, im_minmax, t0, t0_method="geq", T=100, res=50):
    """Drop-in for ``qnmfits.mismatch_omega_grid``: shape ``(res, res)``, indexed ``[Im w, Re w]``."""
    return frequency_grid(_single(times, data), np.linspace(*re_minmax, res), np.linspace(*im_minmax, res), t0, T,
                          modes=modes, Mf=Mf, chif=chif, t0_method=t0_method, mixing=None)  # fmt: skip


def free_frequency_fit(times, data, t0, modes=(), Mf=None, chif=None, t0_method="geq", T=100,
                       min_method="Nelder-Mead"):  # fmt: skip
    """Drop-in for ``qnmfits.free_frequency_fit``: the best-fit complex frequency of one extra damped sinusoid."""
    if min_method == "Nelder-Mead":
        wf = _single(times, data)
        omega_fixed, _ = _model_terms(parse_modes(modes), [(2, 2)], chif, Mf, None)
        win = _Windows(wf.times, wf.data_array([(2, 2)]), [t0], T, t0_method)
        A_fixed = np.exp(-1j * win.t[0, :, None] * omega_fixed[None, :])[None]
        args = (A_fixed, np.ones((1, 1)), np.zeros(1, int), win.t[0], win.valid[0], win.y[0], win.w[0])
        r = minimize(lambda v: float(_projected_mismatch(v, *args)), [1, -0.5], method="Nelder-Mead",
                     bounds=[(0, 2), (-1, 0)], options={"xatol": 1e-8, "disp": False})  # fmt: skip
        return r.x[0] + 1j * r.x[1]
    r = freefrequency(_single(times, data), [1 - 0.5j], t0, T, modes=modes, Mf=Mf, chif=chif, t0_method=t0_method,
                      mixing=None, method=min_method)  # fmt: skip
    return complex(r["free_frequencies"][0])
