"""Linear (analytic Gaussian posterior) QNM fits: :func:`fit` and :func:`map_fit`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .. import _config, core
from ..modes import parse_modes
from ..results import FitResult
from ._common import (
    check_mixing,
    check_visible,
    key_for,
    linear_posterior,
    progress,
    refine_remnant,
    resolve_inputs,
    t0_list,
    window_for,
)

__all__ = ["fit", "map_fit"]


def _nonlinear_model(ref: core.Terms, mean, include_chif, include_Mf, inputs, modes, mapped, mixing, window):
    """Full (non-linearised) model evaluated at the posterior mean of every parameter."""
    k = 2 * len(ref)
    chif = float(mean[k]) if include_chif else ref.chif
    Mf = float(mean[k + int(include_chif)]) if include_Mf else ref.Mf
    if not (0 <= chif < 1) or Mf <= 0:
        return None
    terms = core.build_terms(modes, inputs.spherical_modes, chif, Mf, mixing, mapped, derivatives=False)
    B0 = core.bases(window, terms)[0]
    C = mean[:k:2] + 1j * mean[1:k:2]
    return jnp.einsum("p,spn->sn", C, B0)


def _fit_one(
    inputs, modes, mapped, t0, T, K, include_chif, include_Mf, t0_method, mixing, refine, num_samples, lite, key
):
    chif, Mf = inputs.chif, inputs.Mf
    if refine:
        chif, Mf = refine_remnant(inputs, modes, t0, T, t0_method, mixing, mapped)
    terms = core.build_terms(modes, inputs.spherical_modes, chif, Mf, mixing, mapped)
    check_visible(terms, inputs.spherical_modes)
    window, noise_model = window_for(inputs, terms, t0, T, t0_method, K)
    lin = linear_posterior(window, terms, include_chif, include_Mf)

    samples = None
    if num_samples:
        samples = core.sample_gaussian(key, lin.mean, lin.F, int(num_samples))

    model = lin.H + jnp.einsum("snq,q->sn", lin.M, lin.mean - lin.theta_ref)
    model_nonlinear = xi2 = xi2_ref = p_values = None
    if not lite:
        model_nonlinear = _nonlinear_model(
            terms, np.asarray(lin.mean), include_chif, include_Mf, inputs, modes, mapped, mixing, window
        )
        if samples is not None:
            xi2 = core.residual_norms(samples, lin.theta_ref, lin.H, lin.M, window.data)
            ref_key = jax.random.fold_in(key, 1)
            xi2_ref = jnp.sort(core.reference_xi2(ref_key, core.noise_spectrum(window), int(num_samples)))
            p_values = jnp.searchsorted(xi2_ref, xi2) / xi2_ref.shape[0]

    return FitResult(
        t0=t0,
        T=T,
        t_peak=inputs.t_peak,
        kind=inputs.waveform.kind,
        terms=terms,
        spherical_modes=inputs.spherical_modes,
        param_names=core.parameter_names(terms, include_chif, include_Mf),
        include_chif=include_chif,
        include_Mf=include_Mf,
        chif_ref=chif,
        Mf_ref=Mf,
        times=window.times,
        data=window.data,
        reference_params=lin.theta_ref,
        reference_amplitudes=lin.C_ref,
        fisher=lin.F,
        b=lin.b,
        mean=lin.mean,
        covariance=lin.cov,
        samples=samples,
        model=model,
        model_nonlinear=model_nonlinear,
        xi2=xi2,
        xi2_reference=xi2_ref,
        p_values=p_values,
        noise=noise_model,
        noise_covariance=window.covariance,
        chi2_reference=float(window.factor * jnp.sum(jnp.abs(lin.wr) ** 2)),
        mixing=mixing,
    )


def fit(
    data,
    modes,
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
    refine_remnant: bool = False,
    num_samples: int = _config.DEFAULT_NUM_SAMPLES,
    lite: bool = False,
    seed: int = 0,
    progress_bar: bool = True,
    t_peak: float = 0.0,
):
    """Bayesian QNM fit with an analytic Gaussian posterior (Sec. II of arXiv:2510.11783).

    Parameters
    ----------
    data
        The waveform: an ``sxs`` ``WaveformModes``, a :class:`bayrnr.Waveform`, a dict ``{(l, m): array}`` (with
        ``times=``) or a 2D array (with ``times=`` and ``spherical_modes=``).
    modes : list
        Modes in the model, e.g. ``[(2, 2, n, 1) for n in range(8)]``. Quadratic/cubic QNMs, constants ``(l, m)``
        and custom frequencies ``(l, m, Re(w), Im(w))`` are also allowed (see :mod:`bayrnr.modes`).
    t0 : float or array_like
        Start time(s) of the analysis window. An array returns a list of results.
    T : float
        Duration of the analysis window.
    Mf, chif : float, optional
        Remnant mass and spin (default: taken from the waveform). With ``include_Mf``/``include_chif`` these are the
        reference point of the linearisation.
    K : optional
        Noise covariance (see :mod:`bayrnr.noise`). Default ``None`` is unit white noise, which reproduces a
        least-squares fit; ``"residual"`` estimates white noise from the least-squares residual; pass e.g.
        ``bayrnr.noise.GPNoise.pretrained("0001")`` for the trained GP model.
    include_Mf, include_chif : bool
        Also fit for the remnant mass/spin.
    spherical_modes : list, optional
        Which (l, m) modes of the data to fit (default: all modes in the data).
    t0_method : {"closest", "geq"}
        How the window start is chosen on the sample grid (see :meth:`bayrnr.Waveform.window`).
    mixing : {"C", "BI", "BII", "D"}, optional
        Mode-mixing prescription for nonlinear QNMs (see :mod:`bayrnr.mixing`). Defaults to "C", or to the
        prescription set with :func:`bayrnr.set_mixing`.
    t_peak : float
        Time of the peak of the (2,2) strain on the data's clock (default 0, i.e. data with t = 0 at the peak).
        Only Gaussian direct-wave terms (``"GDWnews"``/``"GDWstrain"``) depend on it.
    refine_remnant : bool
        Linearise about the least-squares best-fit (Mf, chif) instead of the given values (slower).
    num_samples : int
        Number of posterior samples to draw (0 for none).
    lite : bool
        Skip the posterior predictive check and the nonlinear model (faster, e.g. for long t0 sweeps).
    seed : int
        Random seed (results are reproducible for a given seed).

    Returns
    -------
    FitResult or list of FitResult
    """
    modes = parse_modes(modes)
    if not modes:
        raise ValueError("Give at least one mode to fit.")
    return _fit_many(data, modes, (), t0, T, Mf, chif, K, include_Mf, include_chif, spherical_modes, times, kind,
                     t0_method, mixing, refine_remnant, num_samples, lite, seed, progress_bar, t_peak)  # fmt: skip


def map_fit(
    data,
    modes,
    mapped_modes,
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
    refine_remnant: bool = False,
    num_samples: int = _config.DEFAULT_NUM_SAMPLES,
    lite: bool = False,
    seed: int = 0,
    progress_bar: bool = True,
    t_peak: float = 0.0,
):
    """Fit with the mode mixing of ``mapped_modes`` left free.

    Each mapped mode gets an independent complex amplitude in every fitted spherical mode (its frequency is still
    the Kerr value), so the fit is not biased by assuming a particular mixing prescription (cf. arXiv:2410.13935).
    The other ``modes`` mix as usual. Other parameters are as in :func:`fit`. Amplitudes of mapped modes are
    addressed as ``result.significance(mode, target=(l, m))``.
    """
    mapped = parse_modes(mapped_modes)
    if not mapped:
        raise ValueError("Give at least one mapped mode.")
    mapped_labels = {m.label for m in mapped}
    modes = [m for m in parse_modes(modes) if m.label not in mapped_labels]
    return _fit_many(data, modes, mapped, t0, T, Mf, chif, K, include_Mf, include_chif, spherical_modes, times, kind,
                     t0_method, mixing, refine_remnant, num_samples, lite, seed, progress_bar, t_peak)  # fmt: skip


def _fit_many(data, modes, mapped, t0, T, Mf, chif, K, include_Mf, include_chif, spherical_modes, times, kind,
              t0_method, mixing, refine, num_samples, lite, seed, progress_bar, t_peak=0.0):  # fmt: skip
    inputs = resolve_inputs(data, times, Mf, chif, kind, spherical_modes, t_peak)
    mixing = check_mixing(mixing, list(modes) + list(mapped))
    t0s, single = t0_list(t0)
    results = [
        _fit_one(inputs, modes, mapped, t, T, K, include_chif, include_Mf, t0_method, mixing, refine, num_samples,
                 lite, key_for(seed, i))
        for i, t in progress(list(enumerate(t0s)), progress_bar, "fitting")
    ]  # fmt: skip
    return results[0] if single else results
