import numpy as np
import pytest

import bayrnr
from bayrnr import gp_training, noise


def test_as_noise_conversions():
    assert isinstance(noise.as_noise(None), noise.WhiteNoise)
    assert noise.as_noise(2.0).variance == 2.0
    assert isinstance(noise.as_noise(np.ones(10)), noise.DiagonalNoise)
    m = noise.as_noise(np.eye(10))
    assert isinstance(m, noise.MatrixNoise) and m.diagonal
    full = np.eye(10) + 0.1 * np.eye(10, k=1) + 0.1 * np.eye(10, k=-1)
    assert not noise.as_noise(full).diagonal
    assert isinstance(noise.as_noise({(2, 2): 1.0, (3, 2): 2.0}), noise.WhiteNoise)
    with pytest.raises(ValueError):
        noise.as_noise("nonsense")


def test_window_slicing_of_array_noise():
    times = np.arange(0, 10, 0.5)
    var = np.linspace(1, 2, len(times))
    n = noise.DiagonalNoise(var)
    idx = slice(3, 9)
    assert np.allclose(n.covariance(times[idx], [(2, 2)], idx)[0], var[idx])
    K = np.diag(var) + 0.01
    m = noise.MatrixNoise(K)
    assert np.allclose(m.covariance(times[idx], [(2, 2)], idx)[0], K[idx, idx])


def test_pretrained_models():
    assert "0001" in noise.available_pretrained()
    gp = noise.GPNoise.pretrained("0001", kind="news")
    assert not gp.diagonal
    wn = noise.GPNoise.pretrained(1, kind="strain", kernel="WN")
    assert wn.diagonal
    hyper = noise.pretrained_hyperparameters("news", "GP")["values"]
    assert hyper["sigma_max"] == pytest.approx(6.92, abs=0.01) and hyper["period"] == pytest.approx(1.68, abs=0.01)
    times = np.arange(17, 117, 0.1)
    cov = np.asarray(gp.covariance(times, [(2, 2), (3, 2)], slice(None)))
    assert cov.shape == (2, len(times), len(times))
    assert np.all(np.linalg.eigvalsh(cov[0]) > 0)
    with pytest.raises(KeyError):
        noise.GPNoise.pretrained("0042")


def test_from_residual_matches_rules():
    times = np.arange(-10, 300, 0.1)
    rng = np.random.default_rng(0)
    r = {(2, 2): 1e-4 * np.exp(-np.clip(times, 0, None) / 10) * (rng.normal(size=times.size) + 1j)}
    residual = bayrnr.Waveform(times, r, kind="news")
    gp = noise.GPNoise.from_residual(residual, Mf=0.95, chif=0.69)
    raw = noise.initial_kernel_parameters(residual, 0.95, 0.69)[(2, 2)]
    hyper = noise.pretrained_hyperparameters("news", "GP")["values"]
    assert gp.params[(2, 2)]["sigma_max"] == pytest.approx(raw["sigma_max"] * hyper["sigma_max"])
    assert gp.params[(2, 2)]["period"] == pytest.approx(raw["period"] * hyper["period"])
    assert gp.params[(2, 2)]["A_max"] == pytest.approx(np.max(np.abs(r[(2, 2)][times > 0])))


def test_time_shift_recovered():
    times = np.arange(-150, 150, 0.1)

    def signal(t):
        return np.exp(-(t**2) / 50) * np.exp(-0.5j * t)

    main = bayrnr.Waveform(times, {(2, 2): signal(times)})
    lower = bayrnr.Waveform(times, {(2, 2): signal(times - 0.37)})
    shift = gp_training.get_time_shift(main, lower, delta=1e-3)
    assert shift == pytest.approx(-0.37, abs=2e-3)


@pytest.mark.slow
def test_training_recovers_hyperparameters():
    times = np.arange(-10, 300, 0.5)
    rng = np.random.default_rng(2)
    raw = {(2, 2): {"sigma_max": 1e-3, "A_max": 1e-3, "A_min_reg": 1e-9, "t_s": 0.0, "smoothness": 1e-3,
                    "length_scale": 12.0, "period": 11.0, "length_scale_2": 12.0, "period_2": 11.0,
                    "a": 0.5}}  # fmt: skip
    true = {"rules": {"sigma_max": "multiply", "period": "multiply"}, "values": {"sigma_max": 4.0, "period": 1.5}}
    params = noise.apply_hyperparameters(raw, true)[(2, 2)]
    mask = (times >= 20) & (times < 80)
    K = np.asarray(bayrnr.kernels.covariance_matrix(times[mask], params, "GP"))
    L = np.linalg.cholesky(K)
    residuals, raws = {}, {}
    for i in range(6):
        r = np.zeros(times.size, complex)
        r[mask] = L @ rng.normal(size=mask.sum()) + 1j * (L @ rng.normal(size=mask.sum()))
        residuals[str(i)] = bayrnr.Waveform(times, {(2, 2): r})
        raws[str(i)] = raw
    out = gp_training.train_hyperparameters(residuals, raws, kernel="GP", training_modes=[(2, 2)])
    vals = out["hyperparameters"]["values"]
    assert vals["sigma_max"] == pytest.approx(4.0, rel=0.15)
    assert vals["period"] == pytest.approx(1.5, rel=0.15)


def test_complex_covariance_reduces_to_real(injection):
    """A real kernel returned as a complex array gives exactly the fit of the real kernel."""
    from bayrnr.kernels import kernel_GP

    gp = noise.GPNoise.pretrained("0001", kind="news")
    params = {lm: gp.params[(2, 2)] for lm in injection["sph"]}
    real = noise.GPNoise(params, kernel=kernel_GP)
    cplx = noise.GPNoise(params, kernel=lambda t, p: kernel_GP(t, p).astype(complex))
    kw = dict(t0=10.0, T=60, spherical_modes=injection["sph"], num_samples=500)
    a = bayrnr.fit(injection["wf"], injection["modes"], K=real, **kw)
    b = bayrnr.fit(injection["wf"], injection["modes"], K=cplx, **kw)
    assert np.allclose(a.mean, b.mean, rtol=1e-8) and np.allclose(a.covariance, b.covariance, rtol=1e-8)
    assert np.isfinite(b.p_value)
    t = np.arange(20, 40, 0.5)
    K = np.asarray(real.covariance(t, [(2, 2)], slice(None))[0])
    r = np.linalg.cholesky(K) @ np.random.default_rng(0).normal(size=(t.size, 2))
    r = r.T
    ll_real = gp_training.gp_log_likelihood(K, r[0]) + gp_training.gp_log_likelihood(K, r[1])
    assert float(gp_training.complex_log_likelihood(K.astype(complex), r[0] + 1j * r[1])) == pytest.approx(
        float(ll_real), rel=1e-10
    )


def test_rotating_and_cosine_kernels():
    gp = noise.GPNoise.pretrained("0001", kind="news")
    rot = noise.GPNoise.pretrained("0001", kind="news", kernel="GProt")
    cos = noise.GPNoise.pretrained("0001", kind="news", kernel="GPcos")
    t = np.arange(17, 57, 0.1)
    K = np.asarray(rot.covariance(t, [(2, 2), (2, -2), (2, 0)], slice(None)))
    assert np.iscomplexobj(K) and np.allclose(K, np.conj(np.swapaxes(K, 1, 2)))
    assert np.all(np.linalg.eigvalsh(K[0]) > 0)
    assert np.allclose(K[2].imag, 0)  # m = 0: no preferred rotation, real cosine kernel
    # same per-mode parameters as the paper's GP, with the kernel's own pooled hyperparameters
    for model in (rot, cos):
        h = noise.pretrained_hyperparameters("news", model.kernel)["values"]
        g = noise.pretrained_hyperparameters("news", "GP")["values"]
        p, q = model.params[(2, 2)], gp.params[(2, 2)]
        assert p["sigma_max"] == pytest.approx(q["sigma_max"] / g["sigma_max"] * h["sigma_max"])
        assert p["period"] == pytest.approx(q["period"] / g["period"] * h["period"])
        assert p["A_min_reg"] == q["A_min_reg"] and p["period_2"] == q["period_2"]
