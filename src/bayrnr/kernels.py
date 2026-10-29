"""Covariance kernels for the numerical-relativity waveform uncertainty (Sec. IV of arXiv:2510.11783).

Each kernel takes the analysis times (in the waveform's absolute time coordinate, peak at t = 0) and a dictionary of
per-mode parameters, and returns the ``(N, N)`` covariance matrix. The parameter names are:

``sigma_max``     amplitude scale ``sigma_0`` of the exponentially decaying envelope (= lambda * A, A = max |residual|)
``A_max``         the maximum residual amplitude A (the envelope is capped at 1.1 * A_max with a smooth minimum)
``A_min_reg``     late-time residual level sigma_min; a jitter ``(regularization * A_min_reg)**2`` is added
``length_scale``  decay time tau = -1 / Im(omega_lm0)
``period``        Wendland timescale P = mu * 2 pi / Re(omega_lm0)
``t_s``           time offset of the envelope (0 in the paper)
``smoothness``    SmoothMin smoothness s (1e-3 in the paper)
``length_scale_2``, ``period_2``, ``a``  extra parameters of the "complicated" kernel GPc; ``period_2`` (the QNM
                  period 2 pi / Re(omega_lm0), negative for m < 0) also sets the oscillation of GPcos and GProt
``rotate``        GProt only: 1 for a phasor rotating as exp(-i Re(omega) t), 0 for m = 0 (no preferred direction)

The white-noise kernel uses ``sigma_max`` only (plus the jitter). GProt returns a complex Hermitian matrix; the others
are real.
"""

from __future__ import annotations

import jax.numpy as jnp

from . import _config  # noqa: F401  (enables 64-bit JAX)

__all__ = [
    "kernel_WN",
    "kernel_GP",
    "kernel_GPC",
    "kernel_GPcos",
    "kernel_GProt",
    "KERNELS",
    "covariance_matrix",
    "smooth_min",
    "wendland",
]

DEFAULT_REGULARIZATION = 1e2


def wendland(tau, q: int = 3, D: int = 1):
    """Wendland compactly supported covariance function of ``tau = |t - t'| / P`` (App. F of the paper)."""
    j = D // 2 + q + 1
    x = jnp.maximum(0.0, 1.0 - tau)
    if q == 0:
        return x**j
    if q == 1:
        return x ** (j + 1) * ((j + 1) * tau + 1)
    if q == 2:
        return x ** (j + 2) * ((j**2 + 4 * j + 3) * tau**2 + (3 * j + 6) * tau + 3) / 3
    if q == 3:
        return (
            x ** (j + 3)
            * ((j**3 + 9 * j**2 + 23 * j + 15) * tau**3 + (6 * j**2 + 36 * j + 45) * tau**2 + (15 * j + 45) * tau + 15)
            / 15
        )
    raise ValueError(f"Wendland kernel not implemented for q={q}.")


def smooth_min(x, x_max, smoothness):
    """Smooth version of ``min(x, x_max)`` (App. C of the paper)."""
    return 0.5 * (x + x_max - jnp.sqrt((x - x_max) ** 2 + smoothness * x_max**2))


def envelope(t, p):
    """Time-dependent standard deviation: exponential decay capped smoothly at 1.1 * A_max (in log space)."""
    log_decay = jnp.log(p["sigma_max"]) - (t - p["t_s"]) / p["length_scale"]
    return jnp.exp(smooth_min(log_decay, jnp.log(1.1 * p["A_max"]), p["smoothness"]))


def _distance(t):
    return jnp.abs(t[:, None] - t[None, :])


def kernel_WN(t, p):
    """White noise: ``sigma_max**2`` on the diagonal."""
    return p["sigma_max"] ** 2 * jnp.eye(len(t))


def kernel_GP(t, p):
    """The paper's standard kernel: q=3 Wendland stationary part times the decaying envelope."""
    env = envelope(t, p)
    return wendland(_distance(t) / jnp.abs(p["period"])) * env[:, None] * env[None, :]


def kernel_GPC(t, p):
    """The "complicated" kernel: mixture of Wendland and periodic stationary parts times the envelope."""
    d = _distance(t)
    periodic = jnp.exp(-2 * jnp.sin(jnp.pi * d / p["period_2"]) ** 2 / p["length_scale_2"] ** 2)
    stationary = p["a"] * wendland(d / jnp.abs(p["period"])) + (1 - p["a"]) * periodic
    env = envelope(t, p)
    return stationary * env[:, None] * env[None, :]


def kernel_GPcos(t, p):
    """Quasi-periodic kernel: the paper's kernel with the stationary part modulated by ``cos(2 pi tau / period_2)``.

    The residual between resolutions oscillates at the QNM frequency of each mode, so its correlation function
    does too; with ``period_2`` the period of the fundamental QNM this needs no extra hyperparameters.
    """
    tau = t[:, None] - t[None, :]
    env = envelope(t, p)
    stationary = wendland(jnp.abs(tau) / jnp.abs(p["period"])) * jnp.cos(2 * jnp.pi * tau / p["period_2"])
    return stationary * env[:, None] * env[None, :]


def kernel_GProt(t, p):
    """Rotating-phasor kernel (complex): the residual is a slowly modulated phasor ``a(t) exp(-i Re(omega) t)``.

    The paper's kernel times ``exp(-i 2 pi tau / period_2)``, with ``period_2 = 2 pi / Re(omega_lm0)`` (negative for
    m < 0), so the real and imaginary parts of the residual are correlated a quarter period apart. This is a
    Hermitian covariance: ``E[r(t) r(t')^*] = 2 K(t, t')`` (for a real kernel this is the usual model of independent
    real and imaginary parts, each with covariance K). For m = 0, where the residual rotates both ways,
    ``rotate = 0`` reduces it to the real ``cos`` kernel (:func:`kernel_GPcos`).
    """
    tau = t[:, None] - t[None, :]
    env = envelope(t, p)
    phase = 2 * jnp.pi * tau / p["period_2"]
    oscillation = jnp.cos(phase) - 1j * p.get("rotate", 1.0) * jnp.sin(phase)
    return wendland(jnp.abs(tau) / jnp.abs(p["period"])) * oscillation * env[:, None] * env[None, :]


KERNELS = {"WN": kernel_WN, "GP": kernel_GP, "GPC": kernel_GPC, "GPc": kernel_GPC, "GPCOS": kernel_GPcos,
           "GPcos": kernel_GPcos, "GPROT": kernel_GProt, "GProt": kernel_GProt}  # fmt: skip


def covariance_matrix(t, params, kernel, regularization: float = DEFAULT_REGULARIZATION):
    """Kernel matrix plus the diagonal jitter ``(regularization * A_min_reg)**2``."""
    kernel = KERNELS[kernel] if isinstance(kernel, str) else kernel
    t = jnp.asarray(t, dtype=jnp.float64)
    jitter = (params.get("A_min_reg", 0.0) * regularization) ** 2
    return kernel(t, params) + jnp.eye(len(t)) * jitter
