"""Package-wide configuration.

BayRNR needs 64-bit floating point precision throughout: QNM amplitudes span many orders of magnitude and the noise
covariance matrices are badly conditioned. JAX defaults to 32-bit, so double precision is switched on as soon as
the package is imported.
"""

import os
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

#: Default number of posterior samples drawn by the linear fits.
DEFAULT_NUM_SAMPLES = 10_000

#: Default quantiles reported for the posterior amplitudes.
DEFAULT_QUANTILES = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)

#: Eigenvalue floor used when inverting the Fisher matrix (Sec. II of arXiv:2510.11783).
FISHER_EIGENVALUE_FLOOR = 1e-10


def cache_dir() -> Path:
    """Directory used to cache downloaded data (CCE waveforms, Cook-Zalutskiy QNM tables).

    Defaults to ``~/.cache/bayrnr`` and can be overridden with the ``BAYRNR_CACHE`` environment variable.
    """
    path = Path(os.environ.get("BAYRNR_CACHE", Path.home() / ".cache" / "bayrnr"))
    path.mkdir(parents=True, exist_ok=True)
    return path


class BayRNRWarning(UserWarning):
    """Warnings issued by BayRNR (e.g. which mode-mixing prescription is in use)."""
