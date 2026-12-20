"""The linearised QNM model and its Gaussian likelihood (Sec. II of arXiv:2510.11783), written in JAX.

Notation: ``S`` spherical modes, ``N`` analysis times, ``P`` complex amplitude terms and ``Q`` real parameters
(``2P`` amplitudes, plus chif and/or Mf if they are free). Real parameters are ordered
``[Re C_0, Im C_0, Re C_1, Im C_1, ..., chif, Mf]``.

The model in spherical mode s is

    h_s(t) = sum_p C_p mu_sp(chif) exp(-i omega_p(chif, Mf) (t - t0)),

linearised in (chif, Mf) about a reference point. Everything the likelihood needs is built from three "basis"
arrays per amplitude term (all with shape ``(S, P, N)``)::

    B0 = mu E,    B1 = (d mu / d chif) E,    B2 = mu t E,    with E = exp(-i omega t),

so the noise whitening (a triangular solve with the Cholesky factor of the covariance) is done once per analysis
window and every model built from the same terms reuses it.

A Gaussian direct wave (GDW, see :func:`gdw_frequency`) has E = exp(-i omega t - c (tau0 t + t^2 / 2)) instead, with c
its damping growth rate in data units (zero for every other term) and tau0 = t0 - t_peak the window start measured
from the strain peak. ``t_peak`` (default 0, i.e. data with t = 0 at the peak) is set per fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cholesky, solve_triangular

from . import _config, kerr
from .mixing import mixing_coefficient, mixing_derivative
from .modes import Mode

# ----------------------------------------------------------------------------------------------------------------------
# Amplitude terms: frequencies and mixing coefficients (host-side, NumPy)
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class Terms:
    """Frequencies and mixing coefficients of the complex-amplitude terms of a model.

    A *term* is usually a mode (QNM, constant or custom frequency) mixing into every spherical mode; a *mapped*
    term is a mode whose amplitude in one particular spherical mode is a free parameter (mixing fixed to 1).
    """

    modes: list  # Mode of each term
    targets: list  # None (mixes via mixing coefficients) or the spherical mode (l, m) of a mapped term
    omega: np.ndarray  # (P,)
    domega_dchi: np.ndarray  # (P,)
    domega_dM: np.ndarray  # (P,)
    mu: np.ndarray  # (S, P)
    dmu_dchi: np.ndarray  # (S, P)
    chif: float
    Mf: float

    @property
    def names(self) -> list[str]:
        return [str(m) if tgt is None else f"{m}->({tgt[0]},{tgt[1]})" for m, tgt in zip(self.modes, self.targets)]

    def __len__(self):
        return len(self.modes)

    def linearised_omega(self, chif, Mf):
        """First-order expansion of the frequencies about the reference point. Broadcasts over sample arrays."""
        chif = jnp.asarray(chif)[..., None]
        Mf = jnp.asarray(Mf)[..., None]
        return self.omega + self.domega_dchi * (chif - self.chif) + self.domega_dM * (Mf - self.Mf)


# Gaussian direct-wave (GDW) constants (alpha, beta, gamma), calibrated by least squares on the (2,2) news of the 114
# non-precessing SXS runs of arXiv:2610.25176, with (2,2,0), (2,2,1), their mirrors and (3,2,0), windows starting at
# t0 = -15, -10, -5, 0 M_f from the (2,2) strain peak, T = 100 M_f. Each run is weighted by p(chi_f) / p_catalog(chi_f),
# which maps the catalog's remnant-spin distribution onto a Gaussian of mean 0.69 (the equal-mass, non-spinning remnant)
# and width 0.1 (direct_waves_modelling/archive/13_spin_weighting.py). For strain data the corresponding constants are
# (0.8545, 0.6480, 0.00877).
GDW = (0.8822, 0.6146, 0.00787)


def gdw_frequency(mode: Mode, chif: float, Mf: float):
    """``(omega_p, d omega_p / d chif)`` of a GDW in ``(l, m)``: alpha m Omega_LR - i beta lambda, with Omega_LR and
    lambda the angular velocity and Lyapunov exponent of the prograde light ring (:func:`bayrnr.kerr.omega_light_ring`).
    With s = t / Mf from the strain peak, the term is exp(-i Mf omega_p s - gamma s^2 / 2)."""
    alpha, beta, _ = GDW
    _, m = mode.ell_m
    w, dw = kerr.omega_light_ring(m, chif, Mf), kerr.domega_light_ring_dchi(m, chif, Mf)
    return complex(alpha * w.real + 1j * beta * w.imag), complex(alpha * dw.real + 1j * beta * dw.imag)


def gdw_rate(terms) -> np.ndarray:
    """(P,) damping growth rate c of each term in data units: gamma / Mf^2 for a GDW, 0 otherwise."""
    return np.array([GDW[2] / terms.Mf**2 if m.kind == "gdw" else 0.0 for m in terms.modes])


def mode_frequency(mode: Mode, chif: float, Mf: float):
    """``(omega, d omega / d chif, d omega / d Mf)`` of a mode."""
    if mode.kind == "constant":
        return 0j, 0j, 0j
    if mode.kind == "custom":
        return mode.custom_omega, 0j, 0j
    if mode.kind == "gdw":
        w, dw = gdw_frequency(mode, chif, Mf)
        return w, dw, -w / Mf
    w = sum(kerr.omega(*c, chif, Mf) for c in mode.components)
    dw = sum(kerr.domega_dchi(*c, chif, Mf) for c in mode.components)
    return complex(w), complex(dw), complex(-w / Mf)


def build_terms(modes, spherical_modes, chif: float, Mf: float, mixing: str = "C", mapped=(),
                derivatives: bool = True) -> Terms:  # fmt: skip
    """Evaluate frequencies and mixing coefficients for ``modes`` (plus ``mapped`` modes) at (chif, Mf).

    ``derivatives=False`` skips the spin derivatives of the mixing coefficients (left as zero), which are costly for
    nonlinear QNMs and not needed when the model is only evaluated, not linearised.
    """
    term_modes, targets = [], []
    for mode in modes:
        term_modes.append(mode)
        targets.append(None)
    for mode in mapped:
        for lm in spherical_modes:
            term_modes.append(mode)
            targets.append(tuple(lm))

    P, S = len(term_modes), len(spherical_modes)
    omega = np.zeros(P, complex)
    domega_dchi = np.zeros(P, complex)
    domega_dM = np.zeros(P, complex)
    mu = np.zeros((S, P), complex)
    dmu = np.zeros((S, P), complex)
    for p, (mode, target) in enumerate(zip(term_modes, targets)):
        omega[p], domega_dchi[p], domega_dM[p] = mode_frequency(mode, chif, Mf)
        for s, lm in enumerate(spherical_modes):
            if target is not None:
                mu[s, p] = 1.0 if tuple(lm) == target else 0.0
            else:
                mu[s, p] = mixing_coefficient(lm, mode, chif, mixing)
                if derivatives:
                    dmu[s, p] = mixing_derivative(lm, mode, chif, mixing)
    return Terms(term_modes, targets, omega, domega_dchi, domega_dM, mu, dmu, float(chif), float(Mf))


def parameter_names(terms: Terms, include_chif: bool, include_Mf: bool) -> list[str]:
    names = []
    for name in terms.names:
        names += [f"Re C{name}", f"Im C{name}"]
    if include_chif:
        names.append("chif")
    if include_Mf:
        names.append("Mf")
    return names


# ----------------------------------------------------------------------------------------------------------------------
# Analysis window and noise whitening
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class Window:
    """Data and noise on one analysis window."""

    times: jnp.ndarray  # absolute times (N,)
    t: jnp.ndarray  # model times t - t0 (N,)
    data: jnp.ndarray  # (S, N)
    noise: jnp.ndarray  # (S, N) variances if diagonal, else (S, N, N) Cholesky factors
    diagonal: bool
    covariance: jnp.ndarray | None  # (S, N) or (S, N, N), kept for the posterior predictive check
    t0: float = 0.0  # window start (t = times - t0)
    t_peak: float = 0.0  # time of the strain peak on the data's clock (the GDW's reference time)

    @property
    def factor(self) -> float:
        """Inner-product prefactor: the mean sampling interval for diagonal noise, otherwise 1 (see noise docs)."""
        if self.diagonal:
            return float((self.times[-1] - self.times[0]) / len(self.times))
        return 1.0

    def whiten(self, x):
        """Apply L^{-1} (L: Cholesky factor of the covariance) along the time axis of ``x`` (shape (S, N, ...))."""
        return _whiten(self.noise, x, self.diagonal)

    def whiten_bases(self, B):
        """Whiten basis arrays of shape (S, P, N) (time axis last)."""
        return jnp.moveaxis(self.whiten(jnp.moveaxis(B, 2, 1)), 1, 2)


@partial(jax.jit, static_argnames=("diagonal",))
def _whiten(noise, x, diagonal):
    if diagonal:
        scale = jnp.sqrt(noise)
        return x / scale.reshape(scale.shape + (1,) * (x.ndim - 2))
    return jax.vmap(lambda L, v: solve_triangular(L, v, lower=True))(noise, x)


@jax.jit
def _batched_cholesky(K):
    return jax.vmap(lambda k: cholesky(k, lower=True))(K)


def make_window(waveform, spherical_modes, t0, T, t0_method, noise_model, t_peak=0.0) -> Window:
    """Slice the data to the analysis window and factorise the noise covariance.

    ``t_peak`` is the time of the strain peak on the data's clock; only GDW terms depend on it.
    """
    index = waveform.window(t0, T, t0_method)
    times = waveform.times[index]
    data = waveform.data_array(spherical_modes)[:, index]
    cov = noise_model.covariance(times, spherical_modes, index)
    # Real covariances: independent real and imaginary parts. Complex (Hermitian) ones, e.g. the GProt kernel,
    # describe a circular complex residual with E[r r^H] = 2K; the whitening below handles both.
    cov = jnp.asarray(cov, dtype=jnp.complex128 if jnp.iscomplexobj(cov) else jnp.float64)
    if noise_model.diagonal:
        if cov.shape != data.shape:
            raise ValueError(f"Diagonal noise has shape {cov.shape}, expected {data.shape}.")
        if bool(jnp.any(cov <= 0)):
            raise ValueError("Noise variances must be positive.")
        noise = cov
    else:
        if cov.shape != (data.shape[0], data.shape[1], data.shape[1]):
            raise ValueError(
                f"Noise covariance has shape {cov.shape}, expected {(data.shape[0],) + data.shape[1:] * 2}."
            )
        noise = _batched_cholesky(cov)
        if bool(jnp.any(jnp.isnan(noise))):
            raise np.linalg.LinAlgError(
                "The noise covariance is not positive definite on this window (Cholesky failed). For GP noise, "
                "try a larger regularization."
            )
    return Window(
        times=jnp.asarray(times),
        t=jnp.asarray(times - t0),
        data=jnp.asarray(data),
        noise=noise,
        diagonal=bool(noise_model.diagonal),
        covariance=cov,
        t0=float(t0),
        t_peak=float(t_peak),
    )


# ----------------------------------------------------------------------------------------------------------------------
# Design matrix
# ----------------------------------------------------------------------------------------------------------------------


def bases(window: Window, terms: Terms):
    """The basis arrays B0, B1, B2 of shape (S, P, N) of ``terms`` on ``window`` (see module docstring)."""
    tau0 = window.t0 - window.t_peak  # window start measured from the strain peak
    return _bases(window.t, tau0, terms.omega, gdw_rate(terms), terms.mu, terms.dmu_dchi)


@jax.jit
def _bases(t, tau0, omega, c, mu, dmu):
    E = jnp.exp(-1j * omega[:, None] * t[None, :] - c[:, None] * (tau0 * t + t**2 / 2)[None, :])
    B0 = mu[:, :, None] * E[None]
    B1 = dmu[:, :, None] * E[None]
    B2 = B0 * t[None, None, :]
    return B0, B1, B2


@partial(jax.jit, static_argnames=("include_chif", "include_Mf"))
def assemble(B0, B1, B2, C_ref, domega_dchi, domega_dM, include_chif, include_Mf):
    """Reference model H* (S, N) and the model matrix (S, N, Q) of derivatives w.r.t. the real parameters.

    Works equally on whitened or unwhitened bases (the map is linear).
    """
    S, P, N = B0.shape
    H = jnp.einsum("p,spn->sn", C_ref, B0)
    amp = jnp.stack([B0, 1j * B0], axis=2).reshape(S, 2 * P, N)
    cols = [amp]
    if include_chif:
        cols.append(jnp.einsum("p,spn->sn", C_ref, B1 - 1j * domega_dchi[None, :, None] * B2)[:, None, :])
    if include_Mf:
        cols.append(jnp.einsum("p,spn->sn", C_ref * (-1j * domega_dM), B2)[:, None, :])
    M = jnp.concatenate(cols, axis=1)
    return H, jnp.moveaxis(M, 1, 2)


def reference_params(C_ref, chif, Mf, include_chif, include_Mf):
    params = [np.stack([C_ref.real, C_ref.imag], axis=-1).reshape(-1)]
    if include_chif:
        params.append([chif])
    if include_Mf:
        params.append([Mf])
    return np.concatenate(params)


def least_squares_amplitudes(B0, data):
    """Unweighted least-squares complex amplitudes (the reference point of the linearisation)."""
    S, P, N = B0.shape
    A = np.moveaxis(np.asarray(B0), 1, 2).reshape(S * N, P)
    C, *_ = np.linalg.lstsq(A, np.asarray(data).reshape(S * N), rcond=None)
    return C


# ----------------------------------------------------------------------------------------------------------------------
# Gaussian posterior
# ----------------------------------------------------------------------------------------------------------------------


@jax.jit
def fisher_and_b(WM, wr, factor):
    """Fisher matrix and b vector from the whitened model matrix (S, N, Q) and whitened residual (S, N)."""
    F = factor * jnp.real(jnp.einsum("snq,snr->qr", jnp.conj(WM), WM))
    b = factor * jnp.real(jnp.einsum("snq,sn->q", jnp.conj(WM), wr))
    return F, b


@jax.jit
def regularised_eigh(F):
    """Eigen-decomposition of the Fisher matrix with eigenvalues floored for numerical stability (paper Sec. II)."""
    vals, vecs = jnp.linalg.eigh(F)
    return jnp.maximum(vals, _config.FISHER_EIGENVALUE_FLOOR), vecs


@jax.jit
def gaussian_posterior(F, b, theta_ref):
    """Posterior mean and covariance of the linearised model with flat priors ("Prior 1")."""
    mean = theta_ref + jnp.linalg.solve(F, b)
    vals, vecs = regularised_eigh(F)
    cov = (vecs / vals) @ vecs.T
    return mean, cov


@partial(jax.jit, static_argnames=("n",))
def sample_gaussian(key, mean, F, n):
    """Draw ``n`` samples from N(mean, F^{-1}) using the regularised eigen-decomposition of F."""
    vals, vecs = regularised_eigh(F)
    z = jax.random.normal(key, (n, mean.shape[0]))
    return mean + (z / jnp.sqrt(vals)) @ vecs.T


def regularised_inverse(F):
    vals, vecs = regularised_eigh(F)
    return (vecs / vals) @ vecs.T


# ----------------------------------------------------------------------------------------------------------------------
# Posterior predictive check (Sec. VII of the paper)
# ----------------------------------------------------------------------------------------------------------------------


@jax.jit
def residual_norms(samples, theta_ref, H, M, data):
    """Squared L2 norm of the data-model residual for each sample, xi^2 = sum |d - h(theta)|^2 (exact, vectorised)."""
    r0 = data - H
    G = jnp.real(jnp.einsum("snq,snr->qr", jnp.conj(M), M))
    g = jnp.real(jnp.einsum("snq,sn->q", jnp.conj(M), r0))
    c = jnp.sum(jnp.abs(r0) ** 2)
    delta = samples - theta_ref
    return c - 2 * delta @ g + jnp.einsum("iq,qr,ir->i", delta, G, delta)


#: Number of leading noise eigenvalues per spherical mode treated exactly in the posterior predictive check.
PPC_EIGENVALUES = 64


@dataclass(frozen=True)
class NoiseSpectrum:
    """The noise eigenvalues needed by the posterior predictive check.

    ``top`` holds the largest eigenvalues (treated exactly); the remaining ones only enter through the mean and variance
    of their contribution to xi^2, which is drawn from a moment-matched gamma distribution. For the GP kernels a few
    dozen eigenvalues carry all but ~1e-6 of the variance, so this is indistinguishable from using every eigenvalue,
    and much faster (no full eigendecomposition, and far fewer random draws).
    """

    top: jnp.ndarray
    rest_mean: float
    rest_var: float


def eigenvalue_spectrum(eigenvalues, k: int | None = None) -> NoiseSpectrum:
    """:class:`NoiseSpectrum` from explicit eigenvalues, keeping the ``k`` largest exactly (default: all)."""
    ev = np.sort(np.ravel(np.asarray(eigenvalues, dtype=float)))[::-1]
    top, rest = (ev, ev[:0]) if k is None else (ev[:k], ev[k:])
    # Each eigenvalue contributes lambda (z^2 + w^2), with mean 2 lambda and variance 4 lambda^2.
    return NoiseSpectrum(jnp.asarray(top), 2 * float(rest.sum()), 4 * float((rest**2).sum()))


def noise_spectrum(window: Window, k: int = PPC_EIGENVALUES) -> NoiseSpectrum:
    """Noise eigenvalues of every spherical mode on the window (see :class:`NoiseSpectrum`)."""
    from scipy.sparse.linalg import eigsh

    cov = np.asarray(window.covariance)
    if window.diagonal:
        return eigenvalue_spectrum(cov, k * cov.shape[0])
    tops, rest_mean, rest_var = [], 0.0, 0.0
    for K in cov:
        N = K.shape[0]
        if N <= 3 * k:
            tops.append(np.linalg.eigvalsh(K))
            continue
        top = eigsh(K, k=k, which="LA", return_eigenvectors=False, v0=np.ones(N, dtype=K.dtype)).real
        tops.append(top)
        # The remainder follows from the trace and Frobenius norm, without computing the other eigenvalues.
        rest_mean += 2 * max(float(np.trace(K).real - top.sum()), 0.0)
        rest_var += 4 * max(float(np.sum(np.abs(K) ** 2) - np.sum(top**2)), 0.0)
    return NoiseSpectrum(jnp.asarray(np.concatenate(tops)), rest_mean, rest_var)


@partial(jax.jit, static_argnames=("n",))
def _reference_draws(key, top, rest_mean, rest_var, n):
    # The real and imaginary parts are independent, each N(0, K): |r|^2 = sum_i lambda_i (z_i^2 + w_i^2), and
    # z^2 + w^2 is exponentially distributed with mean 2.
    k1, k2 = jax.random.split(key)
    e = jax.random.exponential(k1, (n, top.shape[0])) * 2.0
    has_var = rest_var > 0
    shape = rest_mean**2 / jnp.where(has_var, rest_var, 1.0)
    scale = rest_var / jnp.where(rest_mean > 0, rest_mean, 1.0)
    rest = jnp.where(has_var, jax.random.gamma(k2, jnp.where(has_var, shape, 1.0), (n,)) * scale, rest_mean)
    return e @ top + rest


def reference_xi2(key, spectrum, n: int):
    """Draws of xi^2 under the null hypothesis that the residual is a draw from the noise model.

    ``spectrum`` is a :class:`NoiseSpectrum` (or an array of eigenvalues, all treated exactly).
    """
    if not isinstance(spectrum, NoiseSpectrum):
        spectrum = eigenvalue_spectrum(spectrum)
    return _reference_draws(key, spectrum.top, spectrum.rest_mean, spectrum.rest_var, int(n))
