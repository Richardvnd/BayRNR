"""BayRNR ("Bay Runner"): fast Bayesian quasinormal-mode fits to numerical-relativity ringdowns.

Quick start::

    import bayrnr

    wf = bayrnr.load_ext_cce("0001", kind="news")             # or any sxs WaveformModes / dict of modes
    modes = [(2, 2, n, 1) for n in range(8)]

    res = bayrnr.fit(wf, modes, t0=17, T=100, spherical_modes=[(2, 2)])          # least-squares-like, K = 1
    res = bayrnr.fit(wf, modes, t0=17, K="residual", include_Mf=True, include_chif=True)
    noise = bayrnr.noise.GPNoise.pretrained("0001", kind="news")                # the paper's trained GP
    res = bayrnr.fit(wf, modes, t0=17, K=noise, spherical_modes=[(2, 2)])
    print(res.summary())

Main functions
--------------
:func:`fit`            linear fit with analytic Gaussian posterior (optionally with free Mf, chif)
:func:`select`         greedy significance-based mode selection
:func:`map`            fit with free mode mixing for chosen modes
:func:`freefrequency`  one mode with free complex frequency (MCMC), optionally with free mixing
:func:`tail_fit`       QNMs plus a power-law tail (MCMC)
:mod:`ls`              fast least-squares fits (JAX), drop-in compatible with qnmfits

Results are saved and loaded with :func:`save` / :func:`load` (HDF5). Bayes factors between linear fits:
:func:`log_bayes_factor`. Loaders: :func:`load_ext_cce`, :func:`load_sxs`; converters: :class:`Waveform`.

Noise models live in :mod:`bayrnr.noise`; GP training in :mod:`bayrnr.gp_training`.

If you use BayRNR, please cite Dyer & Moore, arXiv:2510.11783.
"""

from . import (
    _config,  # noqa: F401  (switches on 64-bit JAX)
    gp_training,
    kerr,
    ls,
    mixing,
    noise,
)
from ._config import BayRNRWarning
from .cce import ext_cce_ids, load_ext_cce, load_sxs
from .content import ModeContent
from .fits.linear import fit, map_fit
from .fits.nonlinear import MCMCResult, freefrequency, tail_fit
from .fits.select import SelectResult, select
from .io import load, save
from .mixing import get_mixing, set_mixing
from .modes import Mode, parse_mode
from .noise import DiagonalNoise, GPNoise, MatrixNoise, WhiteNoise
from .results import FitResult, log_bayes_factor, mismatch
from .waveform import Waveform, as_waveform

#: ``bayrnr.map`` is an alias of :func:`map_fit` (fit with free mode mixing).
map = map_fit  # noqa: A001

__version__ = "0.1.0"

__all__ = [
    "mismatch",
    "log_bayes_factor",
    "save",
    "load",
    "fit",
    "select",
    "map",
    "map_fit",
    "freefrequency",
    "tail_fit",
    "Waveform",
    "as_waveform",
    "load_ext_cce",
    "ext_cce_ids",
    "load_sxs",
    "ls",
    "FitResult",
    "SelectResult",
    "ModeContent",
    "MCMCResult",
    "Mode",
    "parse_mode",
    "noise",
    "GPNoise",
    "WhiteNoise",
    "DiagonalNoise",
    "MatrixNoise",
    "gp_training",
    "kerr",
    "mixing",
    "set_mixing",
    "get_mixing",
    "BayRNRWarning",
]
