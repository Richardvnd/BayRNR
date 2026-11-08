"""Result objects returned by the fitting functions."""

from __future__ import annotations

import copy
import warnings

import numpy as np

from . import core
from ._config import DEFAULT_QUANTILES, BayRNRWarning
from .modes import parse_mode
from .noise import WhiteNoise

__all__ = [
    "FitResult",
    "mismatch",
    "log_bayes_factor",
    "weighted_quantile",
    "significance_from_gaussian",
    "effective_sample_size",
]


def effective_sample_size(weights) -> float:
    """Kish effective number of samples ``(sum w)^2 / sum w^2`` of a set of importance weights."""
    w = np.asarray(weights, float)
    return float(np.sum(w) ** 2 / np.sum(w**2))


def _warn_low_ess(ess: float, n: int, min_ess=None, what: str = "Importance reweighting"):
    min_ess = max(100.0, 0.1 * n) if min_ess is None else min_ess
    if ess < min_ess:
        warnings.warn(
            f"{what} leaves only {ess:.0f} effective samples out of {n}; the reweighted posterior is unreliable. "
            "Draw more samples (num_samples=...) or use a target closer to the original posterior.",
            BayRNRWarning,
            stacklevel=3,
        )


def weighted_quantile(values, quantiles, weights=None):
    """Quantiles of ``values`` (n_samples, n_params) along axis 0, optionally with importance weights."""
    values = np.asarray(values)
    quantiles = np.atleast_1d(quantiles)
    if weights is None:
        return np.quantile(values, quantiles, axis=0)
    weights = np.asarray(weights)
    order = np.argsort(values, axis=0)
    sorted_values = np.take_along_axis(values, order, axis=0)
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights, axis=0) - 0.5 * sorted_weights
    cumulative /= cumulative[-1]
    return np.array([np.interp(quantiles, cumulative[:, i], sorted_values[:, i]) for i in range(values.shape[1])]).T


def mismatch(a, b, K=None) -> float:
    """Phase-maximised mismatch ``1 - |<a|b>| / sqrt(<a|a><b|b>)`` between two waveforms.

    Parameters
    ----------
    a, b : array_like
        Complex waveforms of shape (S, N) (S spherical modes, N times) or (N,).
    K : array_like, optional
        Noise covariance defining the inner product ``<a|b> = sum_s a_s^H K_s^{-1} b_s``. A scalar, a vector of
        variances (N,) or (S, N), or a covariance matrix (N, N) or (S, N, N). Default: unweighted (K = 1).
    """
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    if a.shape != b.shape:
        raise ValueError(f"Waveforms have different shapes {a.shape} and {b.shape}.")
    S, N = a.shape
    if K is None:
        Ka, Kb = a, b
    else:
        K = np.asarray(K)
        K = K.astype(complex if np.iscomplexobj(K) else float)
        if K.ndim == 0 or K.shape in ((N,), (S, N)):
            Ka, Kb = a / K, b / K
        elif K.shape in ((N, N), (S, N, N)):
            K = np.broadcast_to(K, (S, N, N))
            Ka = np.stack([np.linalg.solve(K[s], a[s]) for s in range(S)])
            Kb = np.stack([np.linalg.solve(K[s], b[s]) for s in range(S)])
        else:
            raise ValueError(f"K has shape {K.shape}; expected a scalar, (N,), (S, N), (N, N) or (S, N, N) with "
                             f"S = {S}, N = {N}.")  # fmt: skip
    num = np.abs(np.vdot(a, Kb))
    den = np.sqrt(np.vdot(a, Ka).real * np.vdot(b, Kb).real)
    return float(1 - num / den)


def log_bayes_factor(fit_a, fit_b, amplitude_scale: float, **priors) -> float:
    """``log Z_a - log Z_b`` for two linear fits of the same data window and noise model (see
    :meth:`FitResult.log_evidence`; ``priors`` are passed on). Positive values favour ``fit_a``."""
    same = (
        fit_a.times.shape == fit_b.times.shape
        and np.array_equal(fit_a.times, fit_b.times)
        and fit_a.spherical_modes == fit_b.spherical_modes
        and str(fit_a.noise) == str(fit_b.noise)
    )
    if not same:
        raise ValueError("Bayes factors need fits of the same data window, spherical modes and noise model.")
    return fit_a.log_evidence(amplitude_scale, **priors) - fit_b.log_evidence(amplitude_scale, **priors)


def significance_from_gaussian(mean2, cov2):
    """Significance (App. B of arXiv:2510.11783) of a complex amplitude with 2D Gaussian posterior.

    Returns ``(S, log S, |b|^2)`` with ``S = 1 - exp(-|b|^2 / 2)``, ``|b|^2 = mean^T cov^{-1} mean``. ``log S`` is
    computed stably for very significant modes (S -> 1).
    """
    b2 = float(np.asarray(mean2) @ np.linalg.solve(np.asarray(cov2), np.asarray(mean2)))
    log_s = float(np.log(-np.expm1(-0.5 * b2))) if b2 > 0 else -np.inf
    return float(-np.expm1(-0.5 * b2)), log_s, b2


class FitResult:
    """Posterior of a linear (Gaussian) QNM fit at one start time.

    The most useful attributes and methods are

    ``mean``, ``covariance``, ``samples``, ``param_names``
        Gaussian posterior on the real parameters ``[Re C_0, Im C_0, ..., chif, Mf]`` (flat priors).
    ``mean_amplitudes``, ``amplitude_samples``
        Complex amplitudes ``C_p`` (one per mode), as mean and as samples.
    ``amplitudes``, ``phases``
        ``|C_p|`` and ``arg C_p`` for every sample.
    ``significance(mode)``, ``significances()``
        Bayesian significance of each mode (App. B of the paper).
    ``quantiles()``
        Quantiles of the amplitude posteriors (optionally with the flat-in-amplitude "Prior 2").
    ``p_values``, ``p_value``
        Posterior predictive check (Sec. VII).
    ``strain_amplitudes()``, ``amplitudes_at(t)``
        Convert amplitudes to the strain domain / a different reference time.
    ``summary()``, ``plot()``, ``corner()``
    """

    def __init__(self, **kw):
        self.t0 = kw["t0"]
        self.t_peak = float(kw.get("t_peak", 0.0))  # strain peak on the data's clock
        self.T = kw["T"]
        self.kind = kw.get("kind")
        self.terms = kw["terms"]
        self.spherical_modes = list(kw["spherical_modes"])
        self.param_names = list(kw["param_names"])
        self.include_chif = kw["include_chif"]
        self.include_Mf = kw["include_Mf"]
        self.chif_ref = kw["chif_ref"]
        self.Mf_ref = kw["Mf_ref"]
        self.times = np.asarray(kw["times"])
        self.data = np.asarray(kw["data"])
        self.reference_params = np.asarray(kw["reference_params"])
        self.reference_amplitudes = np.asarray(kw["reference_amplitudes"])
        self.fisher = np.asarray(kw["fisher"])
        self.b = np.asarray(kw["b"])
        self.mean = np.asarray(kw["mean"])
        self.covariance = np.asarray(kw["covariance"])
        self.samples = np.asarray(kw["samples"]) if kw.get("samples") is not None else None
        self.model = np.asarray(kw["model"])
        self.model_nonlinear = None if kw.get("model_nonlinear") is None else np.asarray(kw["model_nonlinear"])
        self.xi2 = None if kw.get("xi2") is None else np.asarray(kw["xi2"])
        self.xi2_reference = None if kw.get("xi2_reference") is None else np.asarray(kw["xi2_reference"])
        self.p_values = None if kw.get("p_values") is None else np.asarray(kw["p_values"])
        self.noise = kw.get("noise")
        self.noise_covariance = kw.get("noise_covariance")
        self.mixing = kw.get("mixing")
        self.chi2_reference = kw.get("chi2_reference")
        self.extra = kw.get("extra", {})
        self.ess = kw.get("ess")

    # ------------------------------------------------------------------------------------------------------------------
    # Labels and indexing

    @property
    def modes(self) -> list:
        """Mode labels, one per complex amplitude."""
        return [m.label for m in self.terms.modes]

    @property
    def mode_names(self) -> list[str]:
        return self.terms.names

    @property
    def n_amplitudes(self) -> int:
        return len(self.terms)

    def _index(self, mode, target=None) -> int:
        if isinstance(mode, (int, np.integer)):
            return int(mode)
        mode = parse_mode(mode)
        target = None if target is None else tuple(target)
        for p, (m, tgt) in enumerate(zip(self.terms.modes, self.terms.targets)):
            if m.label == mode.label and tgt == target:
                return p
        hint = " (mapped modes need target=(l, m))" if any(t is not None for t in self.terms.targets) else ""
        raise KeyError(f"Mode {mode} is not in this fit{hint}. Fitted modes: {self.mode_names}")

    @property
    def model_times(self) -> np.ndarray:
        return self.times - self.t0

    # ------------------------------------------------------------------------------------------------------------------
    # Amplitudes

    @property
    def mean_amplitudes(self) -> np.ndarray:
        """Posterior mean of the complex amplitudes."""
        P = self.n_amplitudes
        return self.mean[: 2 * P : 2] + 1j * self.mean[1 : 2 * P : 2]

    def _require_samples(self):
        if self.samples is None:
            raise ValueError("This result was computed with num_samples=0; no posterior samples are available.")
        return self.samples

    @property
    def amplitude_samples(self) -> np.ndarray:
        """Complex amplitude samples, shape (n_samples, n_amplitudes)."""
        s = self._require_samples()
        P = self.n_amplitudes
        return s[:, : 2 * P : 2] + 1j * s[:, 1 : 2 * P : 2]

    @property
    def amplitudes(self) -> np.ndarray:
        """``|C|`` for every sample, shape (n_samples, n_amplitudes)."""
        return np.abs(self.amplitude_samples)

    @property
    def phases(self) -> np.ndarray:
        """``arg C`` for every sample, shape (n_samples, n_amplitudes)."""
        return np.angle(self.amplitude_samples)

    @property
    def chif_samples(self) -> np.ndarray:
        if self.include_chif:
            return self._require_samples()[:, self.param_names.index("chif")]
        return np.full(len(self._require_samples()), self.chif_ref)

    @property
    def Mf_samples(self) -> np.ndarray:
        if self.include_Mf:
            return self._require_samples()[:, self.param_names.index("Mf")]
        return np.full(len(self._require_samples()), self.Mf_ref)

    @property
    def prior2_weights(self) -> np.ndarray:
        """Importance weights converting the samples to a prior flat in |C| and arg C ("Prior 2", Eq. 9).

        Normalised to a maximum of 1 (computed in log space, so they cannot overflow with many small amplitudes).
        """
        log_w = -np.sum(np.log(self.amplitudes), axis=1)
        return np.exp(log_w - np.max(log_w))

    @property
    def n_effective(self) -> float:
        """Effective number of samples after Prior-2 reweighting (Eq. 10)."""
        return effective_sample_size(self.prior2_weights)

    def reweight(self, log_weights, min_ess: float | None = None, seed: int = 0) -> FitResult:
        """Importance-reweight the posterior samples, e.g. to change the prior or add a likelihood term.

        Parameters
        ----------
        log_weights : array or callable
            Log importance weights, one per sample (e.g. ``log(new prior / old prior)``). A callable is called with
            this result and must return that array, e.g. ``lambda r: -np.sum(np.log(r.amplitudes), axis=1)``.
        min_ess : float, optional
            Warn (:class:`BayRNRWarning`) if the effective number of samples falls below this. Default: 10% of the
            samples (at least 100).
        seed : int
            Seed for the resampling.

        Returns
        -------
        FitResult
            A copy whose ``samples`` are drawn (with replacement) from the reweighted posterior, so quantiles, corner
            plots and the amplitude methods use the new posterior; ``ess`` is the effective number of samples. The
            analytic mean, covariance, significances and evidence still describe the original posterior.
        """
        samples = self._require_samples()
        log_w = np.asarray(log_weights(self) if callable(log_weights) else log_weights, float)
        if log_w.shape != (len(samples),):
            raise ValueError(f"log_weights must have one value per sample ({len(samples)}), got shape {log_w.shape}.")
        if not np.any(np.isfinite(log_w)):
            raise ValueError("All importance weights are zero (or not finite).")
        w = np.exp(log_w - np.max(log_w[np.isfinite(log_w)]))
        w[~np.isfinite(w)] = 0.0
        ess = effective_sample_size(w)
        _warn_low_ess(ess, len(samples), min_ess)
        idx = np.random.default_rng(seed).choice(len(samples), size=len(samples), p=w / np.sum(w))
        out = copy.copy(self)
        out.samples = samples[idx]
        out.ess = ess
        return out

    def quantiles(self, q=DEFAULT_QUANTILES, prior: int = 1, amplitudes=None) -> dict:
        """Quantiles of ``|C|`` for every mode: ``{q: array(n_amplitudes)}``.

        ``prior=2`` reweights to a prior flat in amplitude and phase. ``amplitudes`` may be passed to use e.g.
        :meth:`strain_amplitudes` instead of the fitted-domain amplitudes.
        """
        values = self.amplitudes if amplitudes is None else np.abs(amplitudes)
        weights = None if prior == 1 else self.prior2_weights
        if weights is not None:
            _warn_low_ess(effective_sample_size(weights), len(weights), what="Reweighting to prior 2")
        table = weighted_quantile(values, q, weights)
        return {float(qi): table[i] for i, qi in enumerate(np.atleast_1d(q))}

    def omega_samples(self) -> np.ndarray:
        """Frequencies of every term for every sample, linearised in (chif, Mf) about the reference point."""
        return np.asarray(self.terms.linearised_omega(self.chif_samples, self.Mf_samples))

    def amplitudes_at(self, t_ref, samples: bool = True) -> np.ndarray:
        """Complex amplitudes referred to time ``t_ref`` instead of ``t0``: ``C(t_ref) = C(t0) exp(-i w (t_ref - t0))``.

        ``t_ref`` is on the data's clock, like ``t0``; ``t_ref="peak"`` means the strain peak, ``t_peak``. Referred
        to the peak, this generalises the old ``decay_corrected`` option (which only corrected the magnitude).
        GDW terms get their Gaussian factor ``exp(-c (tau0 dt + dt^2 / 2))`` with ``tau0 = t0 - t_peak``.
        Frequencies are linearised per sample when chif/Mf are free.
        """
        if isinstance(t_ref, str):
            if t_ref != "peak":
                raise ValueError(f"t_ref must be a time or 'peak' (got {t_ref!r}).")
            t_ref = self.t_peak
        dt = t_ref - self.t0
        tau0 = self.t0 - self.t_peak
        gauss = np.exp(-core.gdw_rate(self.terms) * (tau0 * dt + dt**2 / 2))  # 1 except for GDWs
        if samples:
            omega = self.omega_samples()
            return self.amplitude_samples * np.exp(-1j * omega * dt) * gauss
        return self.mean_amplitudes * np.exp(-1j * self.terms.omega * dt) * gauss

    def strain_amplitudes(self, samples: bool = True) -> np.ndarray:
        """Convert amplitudes fitted to the news or psi4 into strain-domain amplitudes.

        ``C[h] = i C[news] / w`` and ``C[h] = 2 C[psi4] / w^2`` (the factor matches the SXS/scri psi4 convention),
        with frequencies linearised per sample when chif/Mf are free. Constant terms (w = 0) are left unchanged.
        """
        if self.kind not in ("strain", "news", "psi4"):
            raise ValueError("The waveform kind is unknown; pass kind='strain'/'news'/'psi4' when fitting.")
        if samples:
            C, omega = self.amplitude_samples, self.omega_samples()
        else:
            C, omega = self.mean_amplitudes, self.terms.omega
        if self.kind == "strain":
            return C
        zero = np.abs(omega) == 0
        if np.any(zero):
            warnings.warn(
                "Constant (zero-frequency) terms are left unchanged by strain_amplitudes().",
                BayRNRWarning,
                stacklevel=2,
            )
        safe = np.where(zero, 1.0, omega)
        factor = 1j / safe if self.kind == "news" else 2.0 / safe**2
        return np.where(zero, C, C * factor)

    # ------------------------------------------------------------------------------------------------------------------
    # Significance

    def significance(self, mode, target=None, log: bool = False) -> float:
        """Significance ``S`` of one mode (``log=True`` returns ``log S``, accurate when S is close to 1)."""
        p = self._index(mode, target)
        idx = [2 * p, 2 * p + 1]
        s, log_s, _ = significance_from_gaussian(self.mean[idx], self.covariance[np.ix_(idx, idx)])
        return log_s if log else s

    def significances(self, log: bool = False) -> dict:
        """``{mode name: significance}`` for every amplitude term."""
        return {name: self.significance(p, log=log) for p, name in enumerate(self.mode_names)}

    # ------------------------------------------------------------------------------------------------------------------
    # Goodness of fit

    @property
    def p_value(self) -> float | None:
        """Median over posterior samples of the posterior-predictive CDF value (~0.5 for a good fit)."""
        return None if self.p_values is None else float(np.median(self.p_values))

    def mismatch(self, K=None, nonlinear: bool = False) -> float:
        """Mismatch between the data and the mean model (see :func:`bayrnr.mismatch`).

        ``K=None`` gives the unweighted mismatch; ``K="fit"`` weights by the noise covariance used in the fit; any
        other value is a covariance on this window as accepted by :func:`bayrnr.mismatch`. ``nonlinear=True`` uses
        the model with the posterior-mean Mf and chif instead of the linearised model.
        """
        model = self.model_nonlinear if nonlinear else self.model
        if model is None:
            raise ValueError("The nonlinear model is not available for fits run with lite=True.")
        if isinstance(K, str):
            if K != "fit":
                raise ValueError(f'K must be None, "fit" or a covariance (got {K!r}).')
            K = self.noise_covariance
        return mismatch(model, self.data, K)

    # ------------------------------------------------------------------------------------------------------------------
    # Evidence

    def log_evidence(self, amplitude_scale: float, chif_range=(0.0, 1.0), Mf_range=(0.5, 1.5)) -> float:
        """Log Bayesian evidence of the (linearised) model, computed analytically.

        The likelihood is Gaussian in the parameters, so with a Gaussian prior on the amplitudes the evidence
        integral is exact. Priors: ``Re C`` and ``Im C`` of every amplitude ~ N(0, amplitude_scale^2); chif and Mf
        (if free) flat over ``chif_range`` and ``Mf_range`` (their posteriors should lie well inside these ranges).

        The value omits the noise normalisation ``-1/2 log det(2 pi K)``, which is the same for every model fitted to
        the same data window with the same noise model, so only differences (Bayes factors, see
        :func:`bayrnr.log_bayes_factor`) between such fits are meaningful. Evidences depend on the prior widths:
        a larger ``amplitude_scale`` penalises extra modes more (the Occam factor).
        """
        if self.chi2_reference is None:
            raise ValueError("This result does not store the reference chi^2 needed for the evidence.")
        if amplitude_scale <= 0:
            raise ValueError("amplitude_scale must be positive.")
        F, b, theta = self.fisher, self.b, self.reference_params
        Q, n_amp = len(b), 2 * self.n_amplitudes
        prec = np.zeros(Q)
        prec[:n_amp] = 1 / amplitude_scale**2
        m = np.zeros(Q)
        m[:n_amp] = -theta[:n_amp]  # prior mean (zero amplitude) relative to the reference point
        A = F + np.diag(prec)
        g = b + prec * m
        sign, logdet = np.linalg.slogdet(A)
        if sign <= 0:
            raise np.linalg.LinAlgError("The posterior precision matrix is not positive definite.")
        log_z = -0.5 * (self.chi2_reference + m @ (prec * m)) + 0.5 * g @ np.linalg.solve(A, g)
        log_z += 0.5 * Q * np.log(2 * np.pi) - 0.5 * logdet - 0.5 * n_amp * np.log(2 * np.pi * amplitude_scale**2)
        if self.include_chif:
            log_z -= np.log(chif_range[1] - chif_range[0])
        if self.include_Mf:
            log_z -= np.log(Mf_range[1] - Mf_range[0])
        return float(log_z)

    # ------------------------------------------------------------------------------------------------------------------
    # Presentation

    def summary(self, prior: int = 1) -> str:
        """A human-readable table of the posterior."""
        lines = [
            f"BayRNR fit at t0 = {self.t0:g} (T = {self.T:g}), spherical modes {self.spherical_modes}",
            f"reference: Mf = {self.Mf_ref:.6g}, chif = {self.chif_ref:.6g}; noise: {self.noise}",
            "",
            f"{'mode':>28}  {'|C| mean':>11}  {'|C| 5%':>11}  {'|C| 95%':>11}  {'significance':>12}",
        ]
        if isinstance(self.noise, WhiteNoise) and self.noise.variance == 1.0:
            lines.insert(
                2, "note: K = 1 (least squares); widths and significances are not calibrated, pass a noise model K"
            )
        q = self.quantiles((0.05, 0.95), prior=prior) if self.samples is not None else None
        for p, name in enumerate(self.mode_names):
            lo = f"{q[0.05][p]:11.4e}" if q else " " * 11
            hi = f"{q[0.95][p]:11.4e}" if q else " " * 11
            lines.append(f"{name:>28}  {abs(self.mean_amplitudes[p]):11.4e}  {lo}  {hi}  {self.significance(p):12.6f}")
        for name in ("chif", "Mf"):
            if name in self.param_names:
                i = self.param_names.index(name)
                lines.append(f"{name:>28}  {self.mean[i]:11.6f} +/- {np.sqrt(self.covariance[i, i]):.2e}")
        if self.p_values is not None:
            lines.append(f"\nposterior predictive p-value (median): {self.p_value:.3f}")
        return "\n".join(lines)

    def __repr__(self):
        return f"<FitResult t0={self.t0:g} T={self.T:g} modes={self.mode_names}>"

    def to_dict(self) -> dict:
        """Dictionary with (mostly) the keys used by ``bgp_qnm_fits``, for migrating old analysis code."""
        out = {
            "ls_amplitudes": self.reference_amplitudes,
            "chif_ref": self.chif_ref,
            "Mf_ref": self.Mf_ref,
            "frequencies": self.terms.omega,
            "frequency_derivatives": self.terms.domega_dchi,
            "mixing_coefficients": self.terms.mu,
            "mixing_derivatives": self.terms.dmu_dchi,
            "fisher_matrix": self.fisher,
            "covariance": self.covariance,
            "b_vector": self.b,
            "mean": self.mean,
            "mean_amplitude": np.abs(self.mean_amplitudes),
            "mean_phase": np.angle(self.mean_amplitudes),
            "model_array_linear": self.model,
            "model_array_nonlinear": self.model_nonlinear,
            "analysis_times": self.times,
            "data_array_masked": self.data,
            "ref_params": self.reference_params,
            "param_names": self.param_names,
            "p_values": self.p_values,
            "r_squareds": self.xi2,
        }
        if self.samples is not None:
            out.update(
                samples=self.samples,
                sample_amplitudes=self.amplitudes,
                sample_phases=self.phases,
                samples_weights=self.prior2_weights,
                N_effective_samples=self.n_effective,
                unweighted_quantiles=self.quantiles(),
            )
        return out

    def plot(self, spherical_mode=None, ax=None, residual: bool = False):
        """Plot the data and the mean model in one spherical mode (default: the first)."""
        import matplotlib.pyplot as plt

        lm = self.spherical_modes[0] if spherical_mode is None else tuple(spherical_mode)
        s = self.spherical_modes.index(lm)
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 3.5))
        if residual:
            ax.semilogy(self.times, np.abs(self.data[s] - self.model[s]), label="|data - model|")
        else:
            ax.plot(self.times, self.data[s].real, color="k", lw=2, alpha=0.4, label="data (real)")
            ax.plot(self.times, self.model[s].real, color="C3", ls="--", label="model (real)")
        ax.set_xlabel("t")
        ax.set_title(f"spherical mode {lm}, t0 = {self.t0:g}")
        ax.legend()
        return ax

    def corner(self, modes=None, use_amplitudes: bool = False, **kwargs):
        """Corner plot of the posterior on the chosen modes (needs the ``corner`` package)."""
        import corner

        samples = self._require_samples()
        if modes is None:
            idx = list(range(len(self.param_names)))
        else:
            idx = []
            for m in modes if isinstance(modes, list) else [modes]:
                if m in ("chif", "Mf"):
                    idx.append(self.param_names.index(m))
                else:
                    p = self._index(m)
                    idx += [2 * p, 2 * p + 1]
        if use_amplitudes:
            ps = sorted({i // 2 for i in idx if i < 2 * self.n_amplitudes})
            data = np.column_stack([self.amplitudes[:, ps], self.phases[:, ps]])
            labels = [f"|C{self.mode_names[p]}|" for p in ps] + [f"arg C{self.mode_names[p]}" for p in ps]
        else:
            data = samples[:, idx]
            labels = [self.param_names[i] for i in idx]
        return corner.corner(data, labels=labels, **kwargs)
