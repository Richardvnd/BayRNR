"""Fits with nonlinear parameters, sampled with MCMC: :func:`freefrequency` and :func:`tail_fit`.

In both cases the model is ``linear QNM part + extra term(phi)``. The linear amplitudes (and the linearised chif,
Mf if requested) are marginalised analytically, so MCMC only has to explore the few nonlinear parameters ``phi``:

    log L(phi) = -1/2 <r(phi)|r(phi)> + 1/2 b(phi)^T F^{-1} b(phi),     r(phi) = d - H_* - extra(phi),

with ``F`` the Fisher matrix of the linear part and ``b(phi)`` its projection of ``r(phi)``. Given a sample of
``phi`` the linear parameters are Gaussian, so joint posterior samples are cheap (:meth:`MCMCResult.joint_samples`).
The likelihood is written in JAX and vectorised over walkers, and ``emcee`` does the sampling.
"""

from __future__ import annotations

from numbers import Integral

import emcee
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from .. import core
from ..modes import parse_mode, parse_modes, parse_spherical_mode
from ._common import Linear, check_mixing, check_visible, linear_posterior, resolve_inputs, t0_list, window_for

__all__ = ["freefrequency", "tail_fit", "MCMCResult"]


# ----------------------------------------------------------------------------------------------------------------------
# Marginal likelihood
# ----------------------------------------------------------------------------------------------------------------------


def _whiten_extra(noise, x, diagonal):
    if diagonal:
        return x / jnp.sqrt(noise)
    return jax.vmap(lambda L, v: solve_triangular(L, v, lower=True))(noise, x)


def _marginal_loglike(wr0, WM, Finv, factor, w_extra):
    wr = wr0 - w_extra
    chi2 = factor * jnp.sum(jnp.abs(wr) ** 2)
    b = factor * jnp.real(jnp.einsum("snq,sn->q", jnp.conj(WM), wr))
    return -0.5 * chi2 + 0.5 * b @ Finv @ b


def _log_prob_fn(lin, extra, lo, hi, valid=None):
    """Jitted, walker-vectorised log posterior ``phi (n, k) -> (n,)`` of the nonlinear parameters.

    ``extra(phi)`` returns the extra model term (n, S, N); ``valid(phi)`` optionally adds a support constraint.
    """
    window = lin.window
    diagonal, factor = window.diagonal, window.factor
    consts = dict(noise=window.noise, wr0=lin.wr, WM=lin.WM, Finv=core.regularised_inverse(lin.F))

    @jax.jit
    def log_prob(phi, c):
        w_extra = jax.vmap(lambda v: _whiten_extra(c["noise"], v, diagonal))(extra(phi))
        ll = jax.vmap(lambda we: _marginal_loglike(c["wr0"], c["WM"], c["Finv"], factor, we))(w_extra)
        ok = jnp.isfinite(_box_logprior(phi, lo, hi))
        if valid is not None:
            ok = ok & valid(phi)
        return jnp.where(ok, ll, -jnp.inf)

    return lambda phi: log_prob(phi, consts)


def _optimised_start(log_prob_batch, support, nwalkers, rng, n_draws=4096, n_starts=8, ball=1e-4):
    """Walker positions in a small ball around the maximum-posterior point.

    The posterior is often much narrower than the prior, so walkers started uniformly over the prior can take a
    very long time to find it. We evaluate many prior draws at once (cheap: the likelihood is vectorised), refine the
    best few with L-BFGS-B using JAX gradients, and start the walkers around the best optimum.
    """
    from scipy.optimize import minimize

    lo, hi = support[:, 0], support[:, 1]
    width = hi - lo
    eps = 1e-9 * width
    draws = rng.uniform(lo + eps, hi - eps, size=(n_draws, len(lo)))
    lp = np.asarray(log_prob_batch(jnp.asarray(draws)))
    order = np.argsort(np.where(np.isfinite(lp), lp, -np.inf))[::-1][:n_starts]

    # Optimise in coordinates scaled to the prior box so L-BFGS-B is well conditioned.
    neg = jax.jit(jax.value_and_grad(lambda u: -log_prob_batch((lo + u * width)[None, :])[0]))

    def fun(u):
        value, grad = neg(jnp.asarray(u))
        value, grad = float(value), np.asarray(grad)
        if not np.isfinite(value) or not np.all(np.isfinite(grad)):
            return 1e300, np.zeros_like(u)
        return value, grad

    best_u, best_val = (draws[order[0]] - lo) / width, -lp[order[0]]
    for i in order:
        if not np.isfinite(lp[i]):
            continue
        res = minimize(fun, (draws[i] - lo) / width, jac=True, method="L-BFGS-B", bounds=[(1e-9, 1 - 1e-9)] * len(lo))
        if res.fun < best_val:
            best_u, best_val = res.x, res.fun

    start = lo + best_u * width
    walkers = start + ball * width * rng.normal(size=(nwalkers, len(lo)))
    walkers = np.clip(walkers, lo + eps, hi - eps)
    ok = np.isfinite(np.asarray(log_prob_batch(jnp.asarray(walkers))))
    walkers[~ok] = start
    return walkers


def _run_emcee(log_prob_batch, bounds, nwalkers, nsteps, seed, progress, initial=None, initialize="optimize",
               support=None):  # fmt: skip
    bounds = np.asarray(bounds, dtype=float)
    support = bounds if support is None else np.asarray(support, dtype=float)
    ndim = len(bounds)
    rng = np.random.default_rng(seed)
    if initial is None:
        if initialize == "optimize":
            initial = _optimised_start(log_prob_batch, support, nwalkers, rng)
        elif initialize == "prior":
            initial = rng.uniform(support[:, 0], support[:, 1], size=(nwalkers, ndim))
        else:
            raise ValueError("initialize must be 'optimize' or 'prior'.")
    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, lambda x: np.asarray(log_prob_batch(jnp.asarray(x))), vectorize=True
    )
    sampler.random_state = np.random.RandomState(seed).get_state()
    sampler.run_mcmc(initial, nsteps, progress=progress)
    return sampler


def _box_logprior(x, lo, hi):
    inside = jnp.all((x > lo) & (x <= hi), axis=-1)
    return jnp.where(inside, 0.0, -jnp.inf)


# ----------------------------------------------------------------------------------------------------------------------
# Result object
# ----------------------------------------------------------------------------------------------------------------------


class MCMCResult:
    """Posterior from :func:`freefrequency` or :func:`tail_fit`.

    Attributes
    ----------
    samples : ndarray (n_samples, n_params)
        Flattened MCMC samples of the nonlinear parameters, after discarding ``burn_in`` steps.
    param_names : list of str
    bounds : ndarray (n_params, 2)
        Flat-prior ranges.
    sampler : emcee.EnsembleSampler
        The full sampler (``sampler.get_chain()`` etc.).
    linear_param_names : list of str
        Names of the analytically marginalised linear parameters.
    """

    def __init__(self, *, t0, T, samples, param_names, bounds, sampler, burn_in, lin, extra_fn, linear_names,
                 description):  # fmt: skip
        self.t0 = t0
        self.T = T
        self.samples = np.asarray(samples)
        self.param_names = list(param_names)
        self.bounds = np.asarray(bounds)
        self.sampler = sampler
        self.burn_in = burn_in
        self._lin = lin
        self._extra_fn = extra_fn
        self.linear_param_names = list(linear_names)
        self.description = description

    @property
    def times(self):
        if self._lin is None:
            return self._saved["times"]
        return np.asarray(self._lin.window.times)

    @property
    def data(self):
        if self._lin is None:
            return self._saved["data"]
        return np.asarray(self._lin.window.data)

    @property
    def acceptance_fraction(self) -> float:
        return float(np.mean(self.sampler.acceptance_fraction))

    def median(self) -> dict:
        return dict(zip(self.param_names, np.median(self.samples, axis=0)))

    def summary(self) -> str:
        lines = [f"{self.description} at t0 = {self.t0:g} (T = {self.T:g})", ""]
        q = np.quantile(self.samples, [0.05, 0.5, 0.95], axis=0)
        for i, name in enumerate(self.param_names):
            lines.append(f"{name:>16}: {q[1, i]: .6g}  [{q[0, i]: .6g}, {q[2, i]: .6g}]  (90%)")
        lines.append(f"\nacceptance fraction {self.acceptance_fraction:.3f}, {len(self.samples)} samples")
        return "\n".join(lines)

    def __repr__(self):
        return f"<MCMCResult {self.description} t0={self.t0:g}: {self.param_names}>"

    def _conditional(self, phi):
        if self._lin is None:
            raise ValueError("This result was loaded from a file; the linear-model internals needed here are not "
                             "saved. Re-run the fit to use joint_samples() or map_model().")  # fmt: skip
        lin = self._lin
        extra = self._extra_fn(jnp.asarray(phi))  # (n, S, N)
        w_extra = jax.vmap(lambda x: _whiten_extra(lin.window.noise, x, lin.window.diagonal))(extra)
        b_extra = lin.window.factor * jnp.real(jnp.einsum("snq,ksn->kq", jnp.conj(lin.WM), w_extra))
        means = lin.theta_ref + jnp.linalg.solve(lin.F, (lin.b[None, :] - b_extra).T).T
        return extra, means

    def joint_samples(self, n: int | None = None, seed: int = 0, models: bool = True) -> dict:
        """Joint posterior samples of the nonlinear and (marginalised) linear parameters.

        For each MCMC sample the linear parameters are drawn from their conditional Gaussian posterior.

        Returns a dict with ``nonlinear`` (n, k), ``linear`` (n, Q) and, if ``models``, the full models ``model``,
        the linear part ``qnm_model`` and the extra term ``extra_model`` (each (n, S, N)).
        """
        rng = np.random.default_rng(seed)
        phi = self.samples
        if n is not None and n < len(phi):
            phi = phi[rng.choice(len(phi), n, replace=False)]
        lin = self._lin
        extra, means = self._conditional(phi)
        vals, vecs = core.regularised_eigh(lin.F)
        z = jax.random.normal(jax.random.key(seed), means.shape)
        linear = means + (z / jnp.sqrt(vals)) @ vecs.T
        out = {"nonlinear": np.asarray(phi), "linear": np.asarray(linear)}
        if models:
            qnm = lin.H[None] + jnp.einsum("snq,kq->ksn", lin.M, linear - lin.theta_ref)
            out.update(qnm_model=np.asarray(qnm), extra_model=np.asarray(extra), model=np.asarray(qnm + extra))
        return out

    def map_model(self, params=None) -> dict:
        """Model with the nonlinear parameters at ``params`` (default: the posterior median) and the conditional
        posterior mean of the linear parameters."""
        phi = np.median(self.samples, axis=0) if params is None else np.asarray(params, dtype=float)
        extra, means = self._conditional(phi[None, :])
        lin = self._lin
        qnm = lin.H + jnp.einsum("snq,q->sn", lin.M, means[0] - lin.theta_ref)
        return {
            "params": phi,
            "linear": np.asarray(means[0]),
            "model": np.asarray(qnm + extra[0]),
            "qnm_model": np.asarray(qnm),
            "extra_model": np.asarray(extra[0]),
            "times": self.times,
            "data": self.data,
        }


def _ordered(guess, rel):
    lo, hi = guess * rel[0], guess * rel[1]
    return (min(lo, hi), max(lo, hi))


def _prepare_linear(inputs, modes, t0, T, K, include_chif, include_Mf, t0_method, mixing, noise_modes=None):
    """Linear part of the model. With ``K="residual"`` the noise is estimated from a least-squares fit of
    ``noise_modes`` (default: ``modes``)."""
    terms = core.build_terms(modes, inputs.spherical_modes, inputs.chif, inputs.Mf, mixing)
    check_visible(terms, inputs.spherical_modes)
    noise_terms = terms
    if noise_modes is not None and isinstance(K, str):
        noise_terms = core.build_terms(noise_modes, inputs.spherical_modes, inputs.chif, inputs.Mf, mixing,
                                       derivatives=False)  # fmt: skip
    window, noise_model = window_for(inputs, noise_terms, t0, T, t0_method, K)
    if len(terms):
        lin = linear_posterior(window, terms, include_chif, include_Mf)
    else:
        # No linear modes: the "linear part" is empty and the likelihood is just -chi^2/2.
        S, N = window.data.shape
        zeros = jnp.zeros((S, N, 0), complex)
        wr = window.whiten(window.data)
        empty = jnp.zeros((0,))
        lin = Linear(terms, window, False, False, np.zeros(0, complex), empty, jnp.zeros((S, N), complex), zeros,
                     zeros, wr, jnp.zeros((0, 0)), empty, empty, jnp.zeros((0, 0)))  # fmt: skip
    return terms, lin, noise_model


# ----------------------------------------------------------------------------------------------------------------------
# Free-frequency fit
# ----------------------------------------------------------------------------------------------------------------------


def freefrequency(
    data,
    free_mode,
    t0,
    T: float = 100.0,
    *,
    modes=(),
    free_mixing: bool = False,
    Mf: float | None = None,
    chif: float | None = None,
    K=None,
    include_Mf: bool = False,
    include_chif: bool = False,
    spherical_modes=None,
    times=None,
    kind: str | None = None,
    t0_method: str = "closest",
    mixing: str | None = None,
    amplitude_width=0.1,
    frequency_range=(0.9, 1.1),
    damping_range=(0.9, 1.1),
    bounds: dict | None = None,
    nwalkers: int = 20,
    nsteps: int = 1000,
    burn_in: int | None = None,
    initialize: str = "optimize",
    seed: int = 0,
    progress_bar: bool = True,
    t_peak: float = 0.0,
):
    """Fit one mode with a free complex frequency (and amplitude), alongside fixed-frequency ``modes``.

    The free mode's complex amplitude ``A`` and frequency ``w = Re w + i Im w`` are sampled with MCMC; all other
    amplitudes are marginalised analytically. With ``free_mixing=True`` the free mode instead has an independent
    complex amplitude in every spherical mode (no mixing prescription is assumed; cf. arXiv:2410.13935).

    Parameters
    ----------
    free_mode : tuple
        The mode whose frequency is freed (its Kerr frequency and mixing set the prior centre / mixing).
    modes : list
        Other modes in the model (fixed Kerr frequencies).
    amplitude_width : float
        Flat priors on Re A and Im A spanning ``guess +/- amplitude_width * |guess|`` around the least-squares
        amplitude (per spherical mode with ``free_mixing``).
    frequency_range, damping_range : (float, float)
        Flat priors on Re(omega) and Im(omega) relative to the Kerr value (``omega_Kerr * range``).
    bounds : dict, optional
        Absolute prior ranges overriding the relative ones, keyed by parameter name
        (``"Re A"``, ``"Im A"`` or ``"Re A(l,m)"``..., ``"Re omega"``, ``"Im omega"``).
    nwalkers, nsteps, burn_in : int
        emcee settings (``burn_in`` defaults to a quarter of ``nsteps``).
    initialize : {"optimize", "prior"}
        Start the walkers in a small ball around the maximum-posterior point (found by vectorised prior draws plus
        gradient-based optimisation; default), or spread uniformly over the prior.

    Other parameters are as in :func:`bayrnr.fit`. Returns an :class:`MCMCResult` (list for several t0).
    """
    inputs = resolve_inputs(data, times, Mf, chif, kind, spherical_modes, t_peak)
    target = parse_mode(free_mode)
    if not target.is_qnm:
        raise ValueError("free_mode must be a QNM label.")
    modes = [m for m in parse_modes(modes) if m.label != target.label]
    mixing = check_mixing(mixing, modes + [target])
    t0s, single = t0_list(t0)
    burn_in = nsteps // 4 if burn_in is None else int(burn_in)
    out = []
    for i, t in enumerate(t0s):
        out.append(_freefrequency_one(inputs, target, modes, t, T, K, include_chif, include_Mf, t0_method, mixing,
                                      free_mixing, amplitude_width, frequency_range, damping_range, bounds or {},
                                      nwalkers, nsteps, burn_in, seed + i, progress_bar, initialize))  # fmt: skip
    return out[0] if single else out


def _freefrequency_one(inputs, target, modes, t0, T, K, include_chif, include_Mf, t0_method, mixing, free_mixing,
                       amplitude_width, frequency_range, damping_range, bounds, nwalkers, nsteps, burn_in, seed,
                       progress_bar, initialize):  # fmt: skip
    # The free mode is part of the signal, so it is included in the fit used to estimate K="residual".
    terms, lin, noise_model = _prepare_linear(inputs, modes, t0, T, K, include_chif, include_Mf, t0_method, mixing,
                                              noise_modes=[target] + modes)  # fmt: skip
    window = lin.window
    S = len(inputs.spherical_modes)

    # Prior centres: Kerr frequency, least-squares amplitude(s) with the target included.
    omega0, _, _ = core.mode_frequency(target, inputs.chif, inputs.Mf)
    mix = np.array([core.mixing_coefficient(lm, target, inputs.chif, mixing) for lm in inputs.spherical_modes])
    if not free_mixing and not np.any(mix != 0):
        raise ValueError(
            f"The free mode {target} does not appear in any of the fitted spherical modes "
            f"{inputs.spherical_modes}; add one with m = {target.ell_m[1]}."
        )
    t = np.asarray(window.t)
    data = np.asarray(window.data)
    if free_mixing:
        guesses = []
        B0 = np.asarray(core.bases(window, terms)[0])
        for s in range(S):
            cols = [np.exp(-1j * omega0 * t)] + list(B0[s])
            C, *_ = np.linalg.lstsq(np.array(cols).T, data[s], rcond=None)
            guesses.append(C[0])
        names_re = [f"Re A({l},{m})" for l, m in inputs.spherical_modes]
        names_im = [f"Im A({l},{m})" for l, m in inputs.spherical_modes]
    else:
        full = core.build_terms([target] + modes, inputs.spherical_modes, inputs.chif, inputs.Mf, mixing)
        B0 = core.bases(window, full)[0]
        guesses = [core.least_squares_amplitudes(B0, data)[0]]
        names_re, names_im = ["Re A"], ["Im A"]

    names = names_re + names_im + ["Re omega", "Im omega"]
    ranges = [(g.real - amplitude_width * abs(g), g.real + amplitude_width * abs(g)) for g in guesses]
    ranges += [(g.imag - amplitude_width * abs(g), g.imag + amplitude_width * abs(g)) for g in guesses]
    ranges += [_ordered(omega0.real, frequency_range), _ordered(omega0.imag, damping_range)]
    for key, value in bounds.items():
        if key not in names:
            raise KeyError(f"Unknown parameter {key!r} in bounds; parameters are {names}.")
        ranges[names.index(key)] = tuple(value)
    lo, hi = jnp.asarray(np.array(ranges)[:, 0]), jnp.asarray(np.array(ranges)[:, 1])

    n_amp = len(guesses)
    mix_j = jnp.asarray(mix)
    t_j = window.t

    def extra(phi):
        """(n, S, N) contribution of the free mode for parameters phi (n, k)."""
        A = phi[:, :n_amp] + 1j * phi[:, n_amp : 2 * n_amp]
        w = phi[:, 2 * n_amp] + 1j * phi[:, 2 * n_amp + 1]
        E = jnp.exp(-1j * w[:, None] * t_j[None, :])
        coeff = A if free_mixing else A * mix_j[None, :]
        return coeff[:, :, None] * E[:, None, :]

    log_prob = _log_prob_fn(lin, extra, lo, hi)
    sampler = _run_emcee(log_prob, ranges, nwalkers, nsteps, seed, progress_bar, initialize=initialize)
    samples = sampler.get_chain(discard=burn_in, flat=True)
    return MCMCResult(
        t0=t0, T=T, samples=samples, param_names=names, bounds=ranges, sampler=sampler, burn_in=burn_in,
        lin=lin, extra_fn=extra, linear_names=core.parameter_names(terms, include_chif, include_Mf),
        description=f"free-frequency fit of {target}" + (" (free mixing)" if free_mixing else ""),
    )  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------------
# Power-law tail fit
# ----------------------------------------------------------------------------------------------------------------------


def tail_fit(
    data,
    modes,
    tail_modes,
    t0,
    T: float = 100.0,
    *,
    Mf: float | None = None,
    chif: float | None = None,
    K=None,
    include_Mf: bool = False,
    include_chif: bool = False,
    spherical_modes=None,
    times=None,
    kind: str | None = None,
    t0_method: str = "closest",
    mixing: str | None = None,
    amplitude: complex | list | None = None,
    tail_time: float | list | None = None,
    tail_index: float | list | None = None,
    amplitude_real_prior=(-0.01, 0.01),
    amplitude_imag_prior=(-0.01, 0.01),
    tail_time_prior=(-50.0, 40.0),
    tail_index_prior=(1.0, 14.0),
    nwalkers: int = 20,
    nsteps: int = 1000,
    burn_in: int | None = None,
    initialize: str = "optimize",
    seed: int = 0,
    progress_bar: bool = True,
    t_peak: float = 0.0,
):
    """QNM fit plus a power-law tail in selected spherical modes, sampled with MCMC.

    In each spherical mode ``(l, m)`` of ``tail_modes`` the model gains a term

        A_lm * ((t - t_lm) / (t_start - t_lm)) ** (-lambda_lm),

    with ``t_start`` the first time in the analysis window (so ``A_lm`` is the tail amplitude at the start of the
    window). The tail parameters are sampled (flat priors) and the QNM amplitudes marginalised analytically. Any of
    the tail parameters can be fixed by passing ``amplitude``, ``tail_time`` or ``tail_index`` (one value per tail
    mode, or a single value for all).

    The tail time must precede the window (``t_lm < t_start``); samples violating this have zero prior probability.
    ``nwalkers``, ``nsteps``, ``burn_in`` and ``initialize`` are as in :func:`freefrequency`; other parameters are as
    in :func:`bayrnr.fit`. Returns an :class:`MCMCResult`.
    """
    inputs = resolve_inputs(data, times, Mf, chif, kind, spherical_modes, t_peak)
    modes = parse_modes(modes)
    single = isinstance(tail_modes[0], Integral)
    tails = [parse_spherical_mode(lm) for lm in ([tail_modes] if single else tail_modes)]
    missing = [lm for lm in tails if lm not in inputs.spherical_modes]
    if missing:
        raise ValueError(f"Tail modes {missing} are not among the fitted spherical modes {inputs.spherical_modes}.")
    mixing = check_mixing(mixing, modes)
    t0s, single = t0_list(t0)
    burn_in = nsteps // 4 if burn_in is None else int(burn_in)

    def per_tail(value, name):
        if value is None:
            return None
        arr = np.atleast_1d(np.asarray(value))
        if arr.size == 1:
            arr = np.repeat(arr, len(tails))
        if arr.size != len(tails):
            raise ValueError(f"{name} needs one value per tail mode ({len(tails)}).")
        return arr

    fixed = dict(
        amplitude=per_tail(amplitude, "amplitude"),
        tail_time=per_tail(tail_time, "tail_time"),
        tail_index=per_tail(tail_index, "tail_index"),
    )
    priors = dict(A_re=amplitude_real_prior, A_im=amplitude_imag_prior, t=tail_time_prior, lam=tail_index_prior)
    out = []
    for i, t in enumerate(t0s):
        out.append(_tail_one(inputs, modes, tails, t, T, K, include_chif, include_Mf, t0_method, mixing, fixed,
                             priors, nwalkers, nsteps, burn_in, seed + i, progress_bar, initialize))  # fmt: skip
    return out[0] if single else out


def _tail_one(inputs, modes, tails, t0, T, K, include_chif, include_Mf, t0_method, mixing, fixed, priors, nwalkers,
              nsteps, burn_in, seed, progress_bar, initialize):  # fmt: skip
    terms, lin, noise_model = _prepare_linear(inputs, modes, t0, T, K, include_chif, include_Mf, t0_method, mixing)
    window = lin.window
    S, N = window.data.shape
    n_tail = len(tails)
    rows = jnp.asarray([inputs.spherical_modes.index(lm) for lm in tails])
    labels = [f"({l},{m})" for l, m in tails]

    names, ranges = [], []
    if fixed["amplitude"] is None:
        names += [f"Re A{lb}" for lb in labels] + [f"Im A{lb}" for lb in labels]
        ranges += [priors["A_re"]] * n_tail + [priors["A_im"]] * n_tail
    if fixed["tail_time"] is None:
        names += [f"t_tail{lb}" for lb in labels]
        ranges += [priors["t"]] * n_tail
    if fixed["tail_index"] is None:
        names += [f"lambda{lb}" for lb in labels]
        ranges += [priors["lam"]] * n_tail
    if not names:
        raise ValueError("All tail parameters are fixed: there is nothing to sample.")
    lo, hi = jnp.asarray(np.array(ranges)[:, 0]), jnp.asarray(np.array(ranges)[:, 1])
    times = window.times
    t_start = times[0]

    def unpack(phi):
        k = 0
        if fixed["amplitude"] is None:
            A = phi[:, k : k + n_tail] + 1j * phi[:, k + n_tail : k + 2 * n_tail]
            k += 2 * n_tail
        else:
            A = jnp.broadcast_to(jnp.asarray(fixed["amplitude"], complex), (phi.shape[0], n_tail))
        if fixed["tail_time"] is None:
            tt = phi[:, k : k + n_tail]
            k += n_tail
        else:
            tt = jnp.broadcast_to(jnp.asarray(fixed["tail_time"], float), (phi.shape[0], n_tail))
        if fixed["tail_index"] is None:
            lam = phi[:, k : k + n_tail]
        else:
            lam = jnp.broadcast_to(jnp.asarray(fixed["tail_index"], float), (phi.shape[0], n_tail))
        return A, tt, lam

    def extra(phi):
        A, tt, lam = unpack(phi)
        ratio = (times[None, None, :] - tt[:, :, None]) / (t_start - tt[:, :, None])
        safe = jnp.where(ratio > 0, ratio, 1.0)
        tail = A[:, :, None] * safe ** (-lam[:, :, None])
        full = jnp.zeros((phi.shape[0], S, N), complex)
        return full.at[:, rows, :].set(tail)

    # The tail time must precede the window.
    log_prob = _log_prob_fn(lin, extra, lo, hi, valid=lambda phi: jnp.all(unpack(phi)[1] < t_start, axis=-1))

    # Walkers must start inside the support (tail time before the window start).
    r = np.array(ranges, dtype=float)
    if fixed["tail_time"] is None:
        k = 0 if fixed["amplitude"] is not None else 2 * n_tail
        r[k : k + n_tail, 1] = np.minimum(r[k : k + n_tail, 1], float(t_start) - 1e-6)
        if np.any(r[k : k + n_tail, 1] <= r[k : k + n_tail, 0]):
            raise ValueError("The tail-time prior lies entirely after the window start; widen tail_time_prior.")
    sampler = _run_emcee(log_prob, ranges, nwalkers, nsteps, seed, progress_bar, initialize=initialize, support=r)
    samples = sampler.get_chain(discard=burn_in, flat=True)
    return MCMCResult(
        t0=t0, T=T, samples=samples, param_names=names, bounds=ranges, sampler=sampler, burn_in=burn_in,
        lin=lin, extra_fn=extra, linear_names=core.parameter_names(terms, include_chif, include_Mf),
        description=f"power-law tail fit in {tails}",
    )  # fmt: skip
