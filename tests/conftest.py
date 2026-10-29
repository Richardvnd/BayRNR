import numpy as np
import pytest

import bayrnr
from bayrnr import kerr

CHIF, MF = 0.69, 0.95
T0 = 10.0


def ringdown(times, modes, amplitudes, spherical_modes, chif=CHIF, Mf=MF, t0=T0):
    """Noise-free multi-mode ringdown (linear QNMs only)."""
    return {
        lm: sum(
            c * kerr.mu(*lm, *m, chif) * np.exp(-1j * kerr.omega(*m, chif, Mf) * (times - t0))
            for c, m in zip(amplitudes, modes)
        )
        for lm in spherical_modes
    }


@pytest.fixture
def injection():
    times = np.arange(-20, 150, 0.1)
    modes = [(2, 2, 0, 1), (2, 2, 1, 1), (3, 2, 0, 1)]
    amplitudes = [1.0 + 0.5j, -2 + 1j, 0.05j]
    sph = [(2, 2), (3, 2)]
    clean = ringdown(times, modes, amplitudes, sph)
    sigma = 1e-4
    rng = np.random.default_rng(1)
    noisy = {k: v + sigma * (rng.normal(size=times.size) + 1j * rng.normal(size=times.size)) for k, v in clean.items()}
    wf = bayrnr.Waveform(times, noisy, Mf=MF, chif=CHIF, kind="strain")
    return dict(times=times, modes=modes, amplitudes=amplitudes, sph=sph, clean=clean, wf=wf, sigma=sigma)
