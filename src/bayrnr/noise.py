"""Noise (waveform-uncertainty) models.

The fitting functions take a noise specification ``K`` describing the covariance of the numerical uncertainty in each
spherical-harmonic mode (the real and imaginary parts are treated as independent with this covariance). You can pass

``None`` (default)
    Unit white noise, ``K = 1``. The posterior mean is then exactly the least-squares fit; the widths are not
    calibrated. Good for a quick look.
``"residual"``
    White noise whose variance in each mode is estimated from the residual of a least-squares fit with the same
    modes. A rough but quick way to get sensible uncertainties.
a number
    White-noise variance (the same for every mode).
a 1D array
    Diagonal covariance: one variance per sample, on the waveform's full time grid.
a 2D array
    Full covariance matrix on the waveform's full time grid (it is sliced to the analysis window).
a dict ``{(l, m): spec}``
    Any of the above, separately for each spherical mode.
a :class:`Noise` object
    e.g. :class:`GPNoise` (the trained Gaussian-process models of the paper), :class:`WhiteNoise`,
    :class:`DiagonalNoise`, :class:`MatrixNoise`, or your own subclass.

**Diagonal noise and the time step.** Following the paper (Sec. V of arXiv:2510.11783), when the covariance is
diagonal the inner product is multiplied by the sampling interval so that it converges to a time integral as the
sampling becomes dense. This does not change posterior means, but it does set the posterior widths.

Trained GP models
-----------------
:meth:`GPNoise.pretrained` loads the per-simulation kernels for the 13 public SXS Ext-CCE simulations used in the
paper. :meth:`GPNoise.from_residual` (or :func:`cce_gp`) builds the same kernel for *any* simulation from the
difference between its two highest resolutions, using the trained pooled hyperparameters. To build a fully custom
model, write a kernel function ``k(times, params) -> (N, N)`` and pass it to :class:`GPNoise`.
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources

import jax
import jax.numpy as jnp
import numpy as np

from . import kerr
from .kernels import KERNELS, covariance_matrix
from .modes import parse_spherical_mode
from .waveform import Waveform, as_waveform

__all__ = [
    "Noise",
    "WhiteNoise",
    "DiagonalNoise",
    "MatrixNoise",
    "GPNoise",
    "as_noise",
    "cce_gp",
    "sxs_gp",
    "pretrained_hyperparameters",
    "available_pretrained",
]


class Noise:
    """Base class for noise models.

    Subclasses implement :meth:`covariance`, returning either the per-sample variances (``diagonal = True``, shape
    ``(S, N)``) or the full covariance matrices (``diagonal = False``, shape ``(S, N, N)``) for the ``S`` requested
    spherical modes on the ``N`` analysis times.
    """

    diagonal: bool = False

    def covariance(self, times, spherical_modes, index: slice):
        """Covariance in each spherical mode on ``times`` (which are ``waveform.times[index]``)."""
        raise NotImplementedError

    def matrices(self, times, spherical_modes, index: slice):
        """Full ``(S, N, N)`` covariance matrices, even for diagonal models."""
        cov = jnp.asarray(self.covariance(times, spherical_modes, index))
        if self.diagonal:
            return jax.vmap(jnp.diag)(cov)
        return cov


def _per_mode(value, spherical_modes, name):
    if isinstance(value, dict):
        out = []
        for lm in spherical_modes:
            if lm not in value:
                raise KeyError(f"{name}: no noise specification for spherical mode {lm}.")
            out.append(value[lm])
        return out
    return [value] * len(spherical_modes)


class WhiteNoise(Noise):
    """White noise with variance ``variance`` (a number, or a dict ``{(l, m): number}``)."""

    diagonal = True

    def __init__(self, variance=1.0):
        if isinstance(variance, dict):
            variance = {parse_spherical_mode(k): float(v) for k, v in variance.items()}
            if any(v <= 0 for v in variance.values()):
                raise ValueError("White-noise variances must be positive.")
        else:
            variance = float(variance)
            if variance <= 0:
                raise ValueError("The white-noise variance must be positive.")
        self.variance = variance

    def covariance(self, times, spherical_modes, index):
        var = _per_mode(self.variance, spherical_modes, "WhiteNoise")
        return jnp.asarray(var)[:, None] * jnp.ones((len(spherical_modes), len(times)))

    def __repr__(self):
        return f"WhiteNoise(variance={self.variance})"


class DiagonalNoise(Noise):
    """Diagonal covariance given as per-sample variances on the waveform's full time grid.

    ``variances`` is an array of shape ``(N_full,)`` (shared by all modes) or a dict ``{(l, m): array}``.
    """

    diagonal = True

    def __init__(self, variances):
        if isinstance(variances, dict):
            variances = {parse_spherical_mode(k): np.asarray(v, dtype=float) for k, v in variances.items()}
        else:
            variances = np.asarray(variances, dtype=float)
        self.variances = variances

    def covariance(self, times, spherical_modes, index):
        rows = []
        for v in _per_mode(self.variances, spherical_modes, "DiagonalNoise"):
            if v.ndim != 1:
                raise ValueError("DiagonalNoise variances must be 1D arrays on the waveform time grid.")
            rows.append(v[index])
        out = jnp.asarray(np.array(rows))
        if out.shape[1] != len(times):
            raise ValueError("DiagonalNoise variances do not match the waveform time grid.")
        return out

    def __repr__(self):
        return "DiagonalNoise(...)"


class MatrixNoise(Noise):
    """Full covariance matrix on the waveform's full time grid (``(N_full, N_full)`` or a dict per mode)."""

    def __init__(self, matrix):
        if isinstance(matrix, dict):
            matrix = {parse_spherical_mode(k): np.asarray(v, dtype=float) for k, v in matrix.items()}
            mats = list(matrix.values())
        else:
            matrix = np.asarray(matrix, dtype=float)
            mats = [matrix]
        for m in mats:
            if m.ndim != 2 or m.shape[0] != m.shape[1]:
                raise ValueError("MatrixNoise expects square covariance matrices.")
        self.matrix = matrix
        # A numerically diagonal matrix is treated like any other diagonal covariance (see module docstring).
        self.diagonal = all(np.count_nonzero(m - np.diag(np.diagonal(m))) == 0 for m in mats)

    def covariance(self, times, spherical_modes, index):
        mats = [m[index, index] for m in _per_mode(self.matrix, spherical_modes, "MatrixNoise")]
        if self.diagonal:
            return jnp.asarray(np.array([np.diagonal(m) for m in mats]))
        return jnp.asarray(np.array(mats))

    def __repr__(self):
        return "MatrixNoise(...)"


# ----------------------------------------------------------------------------------------------------------------------
# Gaussian-process noise
# ----------------------------------------------------------------------------------------------------------------------

_gp_covariance = jax.jit(covariance_matrix, static_argnames=("kernel", "regularization"))


def _data_file(*parts):
    return resources.files("bayrnr").joinpath("data", *parts)


@cache
def _load_tuned(kernel: str, kind: str) -> dict:
    with _data_file("pretrained", f"tuned_{kernel}_{kind}.json").open() as f:
        raw = json.load(f)
    return {sim: {tuple(int(x) for x in lm.split(",")): p for lm, p in d.items()} for sim, d in raw.items()}


@cache
def _load_hyper() -> dict:
    with _data_file("gp_hyperparameters.json").open() as f:
        return json.load(f)


def _kernel_name(kernel) -> str:
    if not isinstance(kernel, str):
        return kernel
    name = kernel.upper()
    if name not in ("WN", "GP", "GPC", "GPCOS", "GPROT"):
        raise ValueError(
            f"Unknown kernel {kernel!r}; choose 'GP', 'WN', 'GPc', 'GPcos' or 'GProt', or pass a kernel function."
        )
    return name


def _check_kind(kind):
    if kind not in ("strain", "news", "psi4"):
        raise ValueError(f"kind must be 'strain', 'news' or 'psi4' (got {kind!r}).")
    return kind


def available_pretrained() -> list[str]:
    """IDs of the SXS Ext-CCE simulations with pretrained GP noise models."""
    return sorted(_load_tuned("GP", "news"))


def pretrained_hyperparameters(kind: str = "news", kernel: str = "GP") -> dict:
    """The pooled hyperparameters (and how they modify the per-mode parameters) trained in the paper."""
    entry = _load_hyper()[_check_kind(kind)][_kernel_name(kernel)]
    return {"rules": dict(entry["rules"]), "values": dict(entry["values"])}


def initial_kernel_parameters(
    residual: Waveform,
    Mf: float,
    chif: float,
    spherical_modes=None,
    amplitude_window=(0.0, np.inf),
    floor_window=(250.0, np.inf),
    smoothness: float = 1e-3,
    time_shift: float = 0.0,
) -> dict:
    """Un-tuned per-mode kernel parameters estimated from a residual between two resolutions (Sec. IV).

    ``A = max |r|`` over ``amplitude_window``, ``sigma_min = mean |r|`` over ``floor_window``, and the timescales come
    from the fundamental prograde QNM of each mode. The pooled hyperparameters are applied afterwards.
    """
    if spherical_modes is None:
        spherical_modes = residual.spherical_modes
    t = residual.times
    amp_mask = (t > amplitude_window[0]) & (t < amplitude_window[1])
    floor_mask = (t > floor_window[0]) & (t < floor_window[1])
    if not amp_mask.any() or not floor_mask.any():
        raise ValueError(
            "The residual does not cover the amplitude/floor windows "
            f"{amplitude_window} and {floor_window}; the paper uses residuals spanning at least 0 < t < 300."
        )
    params = {}
    for ell, m in spherical_modes:
        r = np.abs(residual[(ell, m)])
        w = kerr.omega(ell, m, 0, -1 if m < 0 else 1, chif, Mf)
        A = float(np.max(r[amp_mask]))
        params[(ell, m)] = {
            "sigma_max": A,
            "A_max": A,
            "A_min_reg": float(np.clip(np.mean(r[floor_mask]), 0, None)),
            "t_s": time_shift,
            "smoothness": smoothness,
            "length_scale": -1 / w.imag,
            "period": 2 * np.pi / w.real,
            "length_scale_2": -1 / w.imag,
            "period_2": 2 * np.pi / w.real,
            "a": 0.5,
            "rotate": 0.0 if m == 0 else 1.0,
        }
    return params


def apply_hyperparameters(params: dict, hyperparameters: dict) -> dict:
    """Apply pooled hyperparameters ``{"rules": {...}, "values": {...}}`` to per-mode kernel parameters."""
    out = {}
    for lm, p in params.items():
        q = dict(p)
        for key, rule in hyperparameters["rules"].items():
            value = hyperparameters["values"][key]
            if rule == "multiply":
                q[key] = p[key] * value
            elif rule == "sum":
                q[key] = p[key] + value
            elif rule == "replace":
                q[key] = value
            else:
                raise ValueError(f"Unknown hyperparameter rule {rule!r}.")
        out[lm] = q
    return out


class GPNoise(Noise):
    """Gaussian-process noise model with a per-mode kernel.

    Parameters
    ----------
    params : dict
        ``{(l, m): {parameter: value}}`` (see :mod:`bayrnr.kernels` for the parameter names).
    kernel : {"GP", "WN", "GPc", "GPcos", "GProt"} or callable
        Kernel function ``k(times, params) -> (N, N)``.
    regularization : float
        The jitter ``(regularization * A_min_reg)**2`` is added to the diagonal (epsilon = 100 in the paper).
    """

    def __init__(self, params: dict, kernel="GP", regularization: float = 1e2):
        self.kernel = _kernel_name(kernel)
        self.params = {parse_spherical_mode(lm): {k: float(v) for k, v in p.items()} for lm, p in params.items()}
        self.regularization = float(regularization)
        if isinstance(self.kernel, str):
            self.diagonal = self.kernel == "WN"
        else:
            # Probe a user-supplied kernel to see whether it is diagonal.
            p = next(iter(self.params.values()))
            test = np.asarray(self.kernel(jnp.linspace(0.0, 10.0, 10), p))
            self.diagonal = bool(np.count_nonzero(test - np.diag(np.diagonal(test))) == 0)

    @property
    def spherical_modes(self):
        return list(self.params)

    def covariance(self, times, spherical_modes, index):
        missing = [lm for lm in spherical_modes if lm not in self.params]
        if missing:
            raise KeyError(f"The GP noise model has no parameters for spherical modes {missing}.")
        t = jnp.asarray(times, dtype=jnp.float64)
        kernel = KERNELS[self.kernel] if isinstance(self.kernel, str) else self.kernel
        mats = [_gp_covariance(t, self.params[lm], kernel, self.regularization) for lm in spherical_modes]
        if self.diagonal:
            return jnp.stack([jnp.diag(m) for m in mats])
        return jnp.stack(mats)

    def __repr__(self):
        name = self.kernel if isinstance(self.kernel, str) else getattr(self.kernel, "__name__", "custom")
        return f"GPNoise(kernel={name}, {len(self.params)} spherical modes)"

    @classmethod
    def pretrained(cls, sim_id: str, kind: str = "news", kernel: str = "GP", regularization: float = 1e2):
        """Trained noise model for one of the 13 public SXS Ext-CCE simulations (``"0001"`` ... ``"0013"``).

        These were trained on superrest-frame data (Lev5 vs Lev4, second-smallest worldtube radius, t = 0 at the
        peak of the (2,2) strain), so they are only appropriate for data processed in the same way.
        """
        sim_id = f"{int(sim_id):04d}" if str(sim_id).isdigit() else str(sim_id)
        name = _kernel_name(kernel)
        _check_kind(kind)
        tuned = _load_tuned("GP" if name in ("GPCOS", "GPROT") else name, kind)
        if sim_id not in tuned:
            raise KeyError(f"No pretrained noise model for simulation {sim_id!r}; available: {sorted(tuned)}.")
        params = tuned[sim_id]
        if name in ("GPCOS", "GPROT"):
            # Same per-mode parameters as the paper's GP: undo its pooled hyperparameters, apply this kernel's.
            gp = pretrained_hyperparameters(kind, "GP")
            raw = {lm: {k: v / gp["values"][k] if gp["rules"].get(k) == "multiply" else v for k, v in p.items()}
                   | {"rotate": 0.0 if lm[1] == 0 else 1.0} for lm, p in params.items()}  # fmt: skip
            params = apply_hyperparameters(raw, pretrained_hyperparameters(kind, name))
        return cls(params, kernel=name, regularization=regularization)

    @classmethod
    def from_residual(
        cls,
        residual,
        Mf: float,
        chif: float,
        kind: str | None = None,
        kernel: str = "GP",
        hyperparameters: dict | None = None,
        regularization: float = 1e2,
        times=None,
        **kwargs,
    ):
        """Build the paper's noise model for any simulation from a residual between two resolutions.

        Parameters
        ----------
        residual : Waveform, dict or array
            Difference between the two highest resolutions (see :func:`bayrnr.gp_training.get_residuals`), with
            t = 0 at the peak and covering at least 0 < t < 300 (to measure the late-time floor).
        Mf, chif : float
            Remnant mass and spin.
        kind : {"strain", "news", "psi4"}
            Selects the pooled hyperparameters trained for that quantity (default: the residual's kind).
        kernel : {"GP", "WN", "GPc", "GPcos", "GProt"}
        hyperparameters : dict, optional
            Your own pooled hyperparameters ``{"rules": ..., "values": ...}`` (e.g. from
            :func:`bayrnr.gp_training.train_hyperparameters`) instead of the paper's.
        **kwargs
            Passed to :func:`initial_kernel_parameters` (windows, smoothness, ...).
        """
        residual = as_waveform(residual, times=times)
        name = _kernel_name(kernel)
        if hyperparameters is None:
            kind = kind or residual.kind
            if kind is None:
                raise ValueError("Specify kind='strain', 'news' or 'psi4' to choose the pretrained hyperparameters.")
            hyperparameters = pretrained_hyperparameters(kind, name)
        raw = initial_kernel_parameters(residual, Mf, chif, **kwargs)
        return cls(apply_hyperparameters(raw, hyperparameters), kernel=name, regularization=regularization)


def cce_gp(
    main, lower, Mf=None, chif=None, kind=None, kernel="GP", align_modes=None, residual_kwargs=None, **kwargs
) -> GPNoise:
    """Noise model for a CCE (or any NR) simulation from its two highest resolutions.

    Aligns ``lower`` to ``main`` in time, computes the residual (:func:`bayrnr.gp_training.get_residuals`) and
    calls :meth:`GPNoise.from_residual`. ``Mf``, ``chif`` and ``kind`` default to the values carried by ``main``.

    ``align_modes`` restricts the modes used for the time alignment (all common modes by default, which takes
    ~30 s for a full CCE waveform; the loudest few modes are usually enough). ``residual_kwargs`` are passed to
    ``get_residuals`` and the remaining keyword arguments to :meth:`GPNoise.from_residual`.
    """
    from .gp_training import get_residuals

    main = as_waveform(main)
    lower = as_waveform(lower)
    Mf = Mf if Mf is not None else main.Mf
    chif = chif if chif is not None else main.chif
    if Mf is None or chif is None:
        raise ValueError("Give Mf and chif (the remnant mass and spin), or attach them to the waveform.")
    residual = get_residuals(main, lower, align_modes=align_modes, **(residual_kwargs or {}))
    return GPNoise.from_residual(residual, Mf, chif, kind=kind or main.kind, kernel=kernel, **kwargs)


def sxs_gp(
    name: str,
    kind: str = "news",
    kernel: str = "GP",
    levels=None,
    align_modes=((2, 2), (3, 3), (2, 1), (4, 4)),
    load_kwargs=None,
    **kwargs,
) -> GPNoise:
    """Noise model for any simulation in the SXS catalog, from its two highest resolutions.

    Loads both resolutions with :func:`bayrnr.load_sxs` and calls :func:`cce_gp` (the pooled hyperparameters trained
    on the CCE catalog). Fit the highest resolution, i.e. ``bayrnr.load_sxs(name, kind=kind)``.

    Parameters
    ----------
    name : str
        SXS location, e.g. ``"SXS:BBH:0305"``.
    kind : {"strain", "news", "psi4"}
    kernel : {"GP", "GProt", "GPcos", "GPc", "WN"}
    levels : (int, int), optional
        The two resolutions to use (default: the two highest).
    load_kwargs : dict, optional
        Passed to :func:`bayrnr.load_sxs` (and ``sxs.load``).
    **kwargs
        Passed to :func:`cce_gp`.
    """
    import sxs

    from .cce import load_sxs

    load_kwargs = dict(load_kwargs or {})
    if levels is None:
        levels = sorted(sxs.load(name).lev_numbers)[-2:]
        if len(levels) < 2:
            raise ValueError(f"{name} has fewer than two resolutions ({levels}); a GP noise model needs two.")
    lo, hi = (load_sxs(f"{name}/Lev{lev}", kind=kind, **load_kwargs) for lev in sorted(levels))
    t_end = min(hi.times[-1], lo.times[-1], 300.0) - 1.0
    kwargs.setdefault("floor_window", (min(250.0, t_end - 40.0), np.inf))
    residual_kwargs = {"t_end": t_end, **kwargs.pop("residual_kwargs", {})}
    align = [lm for lm in align_modes if lm in hi and lm in lo]
    return cce_gp(hi, lo, kind=kind, kernel=kernel, align_modes=align, residual_kwargs=residual_kwargs, **kwargs)


def as_noise(K, spherical_modes=None) -> Noise:
    """Convert any supported noise specification (see the module docstring) into a :class:`Noise`.

    ``"residual"`` is handled by the fitting functions, which know the model; it is not accepted here.
    """
    if K is None:
        return WhiteNoise(1.0)
    if isinstance(K, Noise):
        return K
    if isinstance(K, str):
        raise ValueError(f"Unknown noise specification {K!r}. Did you mean 'residual'?")
    if isinstance(K, dict):
        values = list(K.values())
        if all(np.ndim(v) == 0 for v in values):
            return WhiteNoise({lm: float(v) for lm, v in K.items()})
        if all(np.ndim(v) == 1 for v in values):
            return DiagonalNoise(K)
        if all(np.ndim(v) == 2 for v in values):
            return MatrixNoise(K)
        raise ValueError("A dict noise specification must contain all scalars, all 1D arrays or all 2D arrays.")
    arr = np.asarray(K)
    if arr.ndim == 0:
        return WhiteNoise(float(arr))
    if arr.ndim == 1:
        return DiagonalNoise(arr)
    if arr.ndim == 2:
        return MatrixNoise(arr)
    raise ValueError(f"Cannot interpret a noise specification with shape {arr.shape}.")
