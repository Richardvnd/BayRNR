import jax
import numpy as np
import pytest

import bayrnr
from bayrnr import kerr
from bayrnr.kernels import covariance_matrix

from .conftest import CHIF, MF, T0, ringdown


def test_unit_noise_mean_is_least_squares(injection):
    wf = injection["wf"]
    res = bayrnr.fit(wf, injection["modes"], t0=T0, T=100, num_samples=0)
    idx = wf.window(T0, 100)
    t = wf.times[idx]
    cols = []
    for lm in injection["sph"]:
        row = [kerr.mu(*lm, *m, CHIF) * np.exp(-1j * kerr.omega(*m, CHIF, MF) * (t - T0)) for m in injection["modes"]]
        cols.append(np.array(row).T)
    A = np.concatenate(cols)
    d = np.concatenate([wf[lm][idx] for lm in injection["sph"]])
    C, *_ = np.linalg.lstsq(A, d, rcond=None)
    assert np.allclose(res.mean_amplitudes, C, rtol=1e-10, atol=1e-12)
    assert np.allclose(res.reference_amplitudes, C)


def test_recovers_injection_with_remnant(injection):
    res = bayrnr.fit(injection["wf"], injection["modes"], t0=T0, K=injection["sigma"] ** 2, include_chif=True,
                     include_Mf=True, num_samples=2000)  # fmt: skip
    err = np.sqrt(np.diag(res.covariance))
    truth = np.concatenate([[c.real, c.imag] for c in injection["amplitudes"]] + [[CHIF, MF]])
    assert np.all(np.abs(res.mean - truth) < 5 * err)
    assert res.samples.shape == (2000, len(truth))
    assert res.significance((2, 2, 0, 1)) > 0.999
    assert np.isfinite(res.significance((3, 2, 0, 1), log=True))
    assert 0.05 < res.p_value < 0.95
    # the full nonlinear model at the posterior mean agrees with the linearised model
    assert np.max(np.abs(res.model_nonlinear - res.model)) < 1e-3 * np.max(np.abs(res.model))


def test_t0_list_and_reproducibility(injection):
    a = bayrnr.fit(injection["wf"], injection["modes"], t0=[10, 12], num_samples=50, seed=3, progress_bar=False)
    b = bayrnr.fit(injection["wf"], injection["modes"], t0=[10, 12], num_samples=50, seed=3, progress_bar=False)
    assert len(a) == 2 and np.array_equal(a[0].samples, b[0].samples)
    assert not np.array_equal(a[0].samples - a[0].mean, a[1].samples - a[1].mean)  # fresh draws per t0


def test_residual_noise_and_summary(injection):
    res = bayrnr.fit(injection["wf"], injection["modes"], t0=T0, K="residual", num_samples=100)
    var = res.noise.variance[(2, 2)]
    assert 0.8 * injection["sigma"] ** 2 < var < 1.2 * injection["sigma"] ** 2
    assert "(2,2,0,+)" in res.summary()
    assert set(res.to_dict()) >= {"mean", "covariance", "samples", "fisher_matrix"}


def _gp_draw(rng, times, params, n=1):
    K = np.asarray(covariance_matrix(times, params, "GP"))
    L = np.linalg.cholesky(K)
    return (L @ rng.normal(size=(len(times), n)) + 1j * (L @ rng.normal(size=(len(times), n)))).T


@pytest.mark.slow
def test_gp_coverage_and_ppc():
    """With correctly specified correlated noise, credible intervals and the PPC should be calibrated."""
    times = np.arange(-5, 60, 0.25)
    modes = [(2, 2, 0, 1), (2, 2, 1, 1)]
    amps = [1.0 + 0.3j, 0.5 - 1j]
    clean = ringdown(times, modes, amps, [(2, 2)])[(2, 2)]
    w = kerr.omega(2, 2, 0, 1, CHIF, MF)
    params = {"sigma_max": 3e-3, "A_max": 1e-3, "A_min_reg": 1e-7, "t_s": 0.0, "smoothness": 1e-3,
              "length_scale": -1 / w.imag, "period": 1.7 * 2 * np.pi / w.real}  # fmt: skip
    noise = bayrnr.GPNoise({(2, 2): params}, kernel="GP")
    rng = np.random.default_rng(0)
    truth = np.array([amps[0].real, amps[0].imag, amps[1].real, amps[1].imag])
    inside, pvals = [], []
    draws = _gp_draw(rng, times, params, n=60)
    for i, n in enumerate(draws):
        wf = bayrnr.Waveform(times, {(2, 2): clean + n}, Mf=MF, chif=CHIF)
        res = bayrnr.fit(wf, modes, t0=T0, T=40, K=noise, num_samples=400, seed=i)
        z = (res.mean - truth) / np.sqrt(np.diag(res.covariance))
        inside.append(np.abs(z) < 1)
        pvals.append(res.p_value)
    frac = np.mean(inside)
    assert 0.55 < frac < 0.8, frac
    assert 0.3 < np.mean(pvals) < 0.7


def test_select_recovers_injected_modes(injection):
    cands = [(2, 2, n, 1) for n in range(5)] + [(3, 2, n, 1) for n in range(3)] + [(2, 2, 0, -1)]
    sel = bayrnr.select(injection["wf"], cands, t0=T0, K=injection["sigma"] ** 2, num_samples=100)
    assert sorted(sel.modes) == sorted(injection["modes"])
    assert sel.history[-1]["added"] is False
    assert sel.fit is not None and sel.fit.n_amplitudes == 3


def test_map_fit_recovers_mixing(injection):
    res = bayrnr.map(injection["wf"], [(2, 2, 0, 1), (2, 2, 1, 1)], [(3, 2, 0, 1)], t0=T0, K=injection["sigma"] ** 2)
    for lm in injection["sph"]:
        p = res._index((3, 2, 0, 1), target=lm)
        expected = 0.05j * kerr.mu(*lm, 3, 2, 0, 1, CHIF)
        assert abs(res.mean_amplitudes[p] - expected) < 5 * np.sqrt(res.covariance[2 * p, 2 * p])
    with pytest.raises(KeyError):
        res.significance((3, 2, 0, 1))


def test_freefrequency_recovers_frequency(injection):
    res = bayrnr.freefrequency(injection["wf"], (2, 2, 1, 1), t0=T0, modes=[(2, 2, 0, 1), (3, 2, 0, 1)],
                               K=injection["sigma"] ** 2, nsteps=400, progress_bar=False)  # fmt: skip
    true = kerr.omega(2, 2, 1, 1, CHIF, MF)
    med = res.median()
    assert abs(med["Re omega"] - true.real) < 1e-3 and abs(med["Im omega"] - true.imag) < 1e-3
    joint = res.joint_samples(50)
    assert joint["linear"].shape == (50, 4) and joint["model"].shape[0] == 50


def test_tail_fit_runs(injection):
    times, wf = injection["times"], injection["wf"]
    A, tt, lam = 2e-3 + 1e-3j, -5.0, 5.0
    tail = np.where(times > tt, A * (np.clip(times - tt, 1e-12, None) / (T0 - tt)) ** (-lam), 0)
    modes = dict(wf.modes)
    modes[(2, 2)] = modes[(2, 2)] + tail
    wf2 = bayrnr.Waveform(times, modes, Mf=MF, chif=CHIF)
    res = bayrnr.tail_fit(wf2, injection["modes"], [(2, 2)], t0=T0, K=injection["sigma"] ** 2, nsteps=800,
                          nwalkers=24, tail_time_prior=(-20, 9), progress_bar=False)  # fmt: skip
    med = res.median()
    assert abs(med["Re A(2,2)"] - A.real) < 5e-4
    assert np.isfinite(res.map_model()["model"]).all()


def test_custom_and_constant_terms():
    times = np.arange(0, 80, 0.1)
    w = 0.3 - 0.05j
    data = {(2, 2): 0.7 * np.exp(-1j * w * (times - 5)) + 0.01}
    res = bayrnr.fit(data, [(2, 2, 0.3, -0.05), (2, 2)], t0=5, T=60, times=times, Mf=1, chif=0.5, num_samples=0)
    assert np.allclose(res.mean_amplitudes, [0.7, 0.01], atol=1e-8)


def test_input_formats(injection):
    wf = injection["wf"]
    arr = np.array([wf[lm] for lm in injection["sph"]])
    r1 = bayrnr.fit(arr, injection["modes"], t0=T0, times=wf.times, spherical_modes=injection["sph"], Mf=MF,
                    chif=CHIF, num_samples=0)  # fmt: skip
    r2 = bayrnr.fit(dict(wf.modes), injection["modes"], t0=T0, times=wf.times, Mf=MF, chif=CHIF, num_samples=0)
    assert np.allclose(r1.mean, r2.mean)
    with pytest.raises(ValueError, match="remnant"):
        bayrnr.fit(dict(wf.modes), injection["modes"], t0=T0, times=wf.times)


def test_strain_conversion(injection):
    res = bayrnr.fit(injection["wf"], injection["modes"], t0=T0, K=injection["sigma"] ** 2, include_Mf=True,
                     include_chif=True, num_samples=500, kind="news")  # fmt: skip
    strain = res.strain_amplitudes()
    expected = 1j * res.amplitude_samples / res.omega_samples()
    assert np.allclose(strain, expected)
    # the linearised frequencies use dw/dM = -w/M (old code used chif here)
    om = res.omega_samples()
    dM = res.Mf_samples - res.Mf_ref
    dchi = res.chif_samples - res.chif_ref
    lin = res.terms.omega + res.terms.domega_dchi * dchi[:, None] - res.terms.omega / res.Mf_ref * dM[:, None]
    assert np.allclose(om, lin)


def test_jax_x64_enabled():
    assert jax.config.jax_enable_x64


def test_reference_xi2_distribution():
    """|r|^2 for complex noise with independent Re/Im ~ N(0, K): mean 2 sum(l), variance 4 sum(l^2)."""
    from bayrnr import core

    lam = jax.numpy.asarray(np.linspace(0.1, 2.0, 50))
    draws = np.asarray(core.reference_xi2(jax.random.key(0), lam, 200_000))
    assert np.mean(draws) == pytest.approx(2 * float(lam.sum()), rel=5e-3)
    assert np.var(draws) == pytest.approx(4 * float((lam**2).sum()), rel=2e-2)


def test_array_noise_in_fit(injection):
    wf = injection["wf"]
    var = np.full(len(wf.times), injection["sigma"] ** 2)
    r1 = bayrnr.fit(wf, injection["modes"], t0=T0, K=var, num_samples=0)
    r2 = bayrnr.fit(wf, injection["modes"], t0=T0, K=injection["sigma"] ** 2, num_samples=0)
    assert np.allclose(r1.mean, r2.mean) and np.allclose(r1.covariance, r2.covariance)
    K = np.diag(var)
    K[np.arange(len(var) - 1), np.arange(1, len(var))] = 0.1 * injection["sigma"] ** 2
    K[np.arange(1, len(var)), np.arange(len(var) - 1)] = 0.1 * injection["sigma"] ** 2
    r3 = bayrnr.fit(wf, injection["modes"], t0=T0, K=K, num_samples=0)
    assert not r3.noise.diagonal and np.all(np.isfinite(r3.covariance))


def test_mismatch_with_covariance(injection):
    rng = np.random.default_rng(3)
    a = rng.normal(size=(2, 50)) + 1j * rng.normal(size=(2, 50))
    b = a + 0.1 * (rng.normal(size=(2, 50)) + 1j * rng.normal(size=(2, 50)))
    assert bayrnr.mismatch(a, np.exp(0.7j) * a) == pytest.approx(0, abs=1e-14)
    assert bayrnr.mismatch(a, b) == pytest.approx(bayrnr.mismatch(a, b, K=3.0))
    var = rng.uniform(0.5, 2, size=(2, 50))
    by_vector = bayrnr.mismatch(a, b, K=var)
    assert by_vector == pytest.approx(bayrnr.mismatch(a, b, K=np.stack([np.diag(v) for v in var])))
    assert by_vector != pytest.approx(bayrnr.mismatch(a, b))
    with pytest.raises(ValueError):
        bayrnr.mismatch(a, b, K=np.ones(7))

    res = bayrnr.fit(injection["wf"], injection["modes"], t0=T0, K="residual", num_samples=0)
    assert res.mismatch("fit") == pytest.approx(bayrnr.mismatch(res.model, res.data, res.noise_covariance))
    assert 0 <= res.mismatch() < 1e-3 and 0 <= res.mismatch(nonlinear=True) < 1e-3


def test_reduced_noise_spectrum_matches_full():
    """Keeping only the leading GP eigenvalues (plus a moment-matched remainder) leaves the reference unchanged."""
    from bayrnr import core

    times = np.arange(17, 117, 0.1)
    K = bayrnr.GPNoise.pretrained("0001", kind="news")
    window = core.make_window(bayrnr.Waveform(times, {(2, 2): 0 * times, (3, 2): 0 * times}), [(2, 2), (3, 2)],
                              17, 100, "closest", K)  # fmt: skip
    spec = core.noise_spectrum(window)
    assert spec.top.shape[0] == 2 * core.PPC_EIGENVALUES
    full = np.concatenate([np.linalg.eigvalsh(np.asarray(c)) for c in window.covariance])
    assert spec.rest_mean + 2 * float(spec.top.sum()) == pytest.approx(2 * full.sum(), rel=1e-10)
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    key = jax.random.key(1)
    reduced = np.quantile(np.asarray(core.reference_xi2(key, spec, 200_000)), q)
    exact = np.quantile(np.asarray(core.reference_xi2(key, full, 200_000)), q)
    assert np.allclose(reduced, exact, rtol=1e-2)


def test_residual_noise_includes_free_mode(injection):
    """K="residual" in freefrequency estimates the noise with the free mode in the model (it is signal, not noise)."""
    res = bayrnr.freefrequency(injection["wf"], (2, 2, 1, 1), T0, modes=[(2, 2, 0, 1), (3, 2, 0, 1)], K="residual",
                               nsteps=10, nwalkers=8, progress_bar=False)  # fmt: skip
    var = res._lin.window.covariance
    assert np.allclose(var[0], injection["sigma"] ** 2, rtol=0.2)


def test_select_residual_noise_independent_of_candidate_order(injection):
    cands = [(2, 2, 0, 1), (2, 2, 1, 1), (3, 2, 0, 1), (2, 2, 2, 1)]
    kw = dict(K="residual", candidate_type="all", final_fit=False, progress_bar=False)
    a = bayrnr.select(injection["wf"], cands, T0, **kw)
    b = bayrnr.select(injection["wf"], cands[::-1], T0, **kw)
    assert set(a.modes) == set(b.modes) == {(2, 2, 0, 1), (2, 2, 1, 1), (3, 2, 0, 1)}


def test_mixing_derivative_near_zero_spin():
    from bayrnr import mixing
    from bayrnr.modes import parse_mode

    mode = parse_mode((2, 2, 0, 1, 2, 2, 0, 1))
    d0 = mixing.mixing_derivative((4, 4), mode, 0.0)
    assert np.isfinite(d0)
    assert d0 == pytest.approx(mixing.mixing_derivative((4, 4), mode, 1e-5), rel=1e-2, abs=1e-6)


def test_prior2_weights_do_not_overflow(injection):
    res = bayrnr.fit(injection["wf"], injection["modes"], t0=T0, K="residual", num_samples=200)
    res.samples = res.samples * 1e-200  # tiny amplitudes: the raw weights would overflow
    w = res.prior2_weights
    assert np.all(np.isfinite(w)) and w.max() == 1.0 and res.n_effective > 0


def test_select_look_elsewhere_threshold(injection):
    cands = [(2, 2, n, 1) for n in range(5)] + [(3, 2, n, 1) for n in range(3)] + [(2, 2, 0, -1)]
    kw = dict(t0=T0, K=injection["sigma"] ** 2, threshold=0.9, final_fit=False, progress_bar=False)
    sel = bayrnr.select(injection["wf"], cands, look_elsewhere=True, **kw)
    assert sorted(sel.modes) == sorted(injection["modes"])
    for step in sel.history:
        assert step["threshold"] == pytest.approx(0.9 ** (1 / len(step["candidates"])))
    plain = bayrnr.select(injection["wf"], cands, **kw)
    assert all(step["threshold"] == pytest.approx(0.9) for step in plain.history)


def test_modes_outside_fitted_spherical_modes(injection):
    hidden = (2, 2, 0, 1, 2, 1, 0, 1)  # lives in m = 3, which is not fitted
    with pytest.raises(ValueError, match="do not appear"):
        bayrnr.fit(injection["wf"], [(2, 2, 0, 1), hidden], t0=T0, K=injection["sigma"] ** 2)
    with pytest.warns(bayrnr.BayRNRWarning, match="are ignored"):
        sel = bayrnr.select(injection["wf"], [(2, 2, 0, 1), (2, 2, 1, 1), hidden], t0=T0, K=injection["sigma"] ** 2,
                            final_fit=False, progress_bar=False)  # fmt: skip
    assert hidden not in sel.modes


def test_select_prune(injection):
    cands = [(2, 2, n, 1) for n in range(5)] + [(3, 2, n, 1) for n in range(3)] + [(2, 2, n, -1) for n in range(3)]
    kw = dict(t0=T0, K=injection["sigma"] ** 2, final_fit=False, progress_bar=False)
    sel = bayrnr.select(injection["wf"], cands, prune=True, **kw)
    assert sorted(sel.modes) == sorted(injection["modes"])
    # forcing a redundant mode in first: pruning removes it once the injected modes are in the model
    forward = bayrnr.select(injection["wf"], cands, modes=[], candidate_type="all", threshold=0.5, **kw)
    pruned = bayrnr.select(injection["wf"], cands, modes=[], candidate_type="all", threshold=0.5, prune=True, **kw)
    assert set(map(tuple, pruned.modes)) <= set(map(tuple, forward.modes))
    assert set(map(tuple, injection["modes"])) <= set(map(tuple, pruned.modes))
    assert all(
        step.get("removed") for step in pruned.history[len(pruned.history) - (len(forward.modes) - len(pruned.modes)) :]
    )


def test_reweight(injection):
    res = bayrnr.fit(injection["wf"], injection["modes"], t0=T0, K=injection["sigma"] ** 2, num_samples=4000)
    # a broad Gaussian factor on Re C_220 leaves most samples effective and shifts nothing much
    mild = res.reweight(lambda r: -0.5 * ((r.samples[:, 0] - res.mean[0]) / (10 * np.std(r.samples[:, 0]))) ** 2)
    assert mild.ess > 3000 and mild.samples.shape == res.samples.shape
    assert np.allclose(np.mean(mild.samples, axis=0), res.mean, atol=5 * np.sqrt(np.diag(res.covariance)) / 20)
    # a cut keeping only the upper tail of Re C_220 triggers the warning
    cut = np.where(res.samples[:, 0] > np.quantile(res.samples[:, 0], 0.99), 0.0, -np.inf)
    with pytest.warns(bayrnr.BayRNRWarning, match="effective samples"):
        tail = res.reweight(cut)
    assert np.all(tail.samples[:, 0] > np.quantile(res.samples[:, 0], 0.99))
    with pytest.raises(ValueError, match="one value per sample"):
        res.reweight(np.zeros(3))


def test_set_mixing(injection):
    quad = (2, 1, 0, 1, 2, 1, 0, 1)
    kw = dict(t0=T0, K=injection["sigma"] ** 2, num_samples=0)
    modes = injection["modes"] + [quad]
    explicit = bayrnr.fit(injection["wf"], modes, mixing="BI", **kw)
    assert bayrnr.get_mixing() == "C"
    try:
        bayrnr.set_mixing("BI")
        implicit = bayrnr.fit(injection["wf"], modes, **kw)
        assert np.allclose(implicit.terms.mu, explicit.terms.mu)
        r_ls = bayrnr.ls.fit(injection["wf"], modes, T0)
        r_ls_bi = bayrnr.ls.fit(injection["wf"], modes, T0, mixing="BI")
        assert np.allclose(r_ls["C"], r_ls_bi["C"])
        with pytest.raises(ValueError):
            bayrnr.set_mixing("E")
    finally:
        bayrnr.set_mixing("C")


def test_gdw_recovered_at_any_start_time():
    """A QNM plus the Gaussian direct wave (defined relative to the peak) is fitted exactly from any t0."""
    times = np.arange(-20, 60, 0.1)
    s = times / MF
    gdw = bayrnr.parse_mode((2, 2, "GDWnews"))
    w_p, _ = bayrnr.core.gdw_frequency(gdw, CHIF, 1.0)
    h_gdw = np.exp(-1j * w_p * s - bayrnr.core.GDW["GDWnews"][2] * s**2 / 2)  # amplitude 1 at the peak
    h = 0.5 * kerr.mu(2, 2, 2, 2, 0, 1, CHIF) * np.exp(-1j * kerr.omega(2, 2, 0, 1, CHIF, MF) * times) + 0.3j * h_gdw
    wf = bayrnr.Waveform(times, {(2, 2): h}, Mf=MF, chif=CHIF, kind="news")
    for t0 in (-5.0, 10.0):
        res = bayrnr.fit(wf, [(2, 2, 0, 1), gdw], t0=t0, T=30, K=1e-6, num_samples=0, lite=True)
        assert np.allclose(res.amplitudes_at(0.0, samples=False), [0.5, 0.3j], atol=1e-8)
    with pytest.raises(NotImplementedError):
        bayrnr.fit(wf, [gdw], t0=0, K=1e-6, include_Mf=True, num_samples=0)


def test_gdw_with_peak_away_from_zero(tmp_path):
    """Data whose strain peak is at t = t_peak != 0 are fitted correctly when ``t_peak`` is given."""
    t_peak = 7.0
    times = np.arange(-20, 60, 0.1) + t_peak
    s = (times - t_peak) / MF
    gdw = bayrnr.parse_mode((2, 2, "GDWnews"))
    w_p, _ = bayrnr.core.gdw_frequency(gdw, CHIF, 1.0)
    h_gdw = np.exp(-1j * w_p * s - bayrnr.core.GDW["GDWnews"][2] * s**2 / 2)  # amplitude 1 at the peak
    qnm = kerr.mu(2, 2, 2, 2, 0, 1, CHIF) * np.exp(-1j * kerr.omega(2, 2, 0, 1, CHIF, MF) * (times - t_peak))
    wf = bayrnr.Waveform(times, {(2, 2): 0.5 * qnm + 0.3j * h_gdw}, Mf=MF, chif=CHIF, kind="news")
    for t0 in (t_peak - 5.0, t_peak + 10.0):
        res = bayrnr.fit(wf, [(2, 2, 0, 1), gdw], t0=t0, T=30, K=1e-6, num_samples=0, lite=True, t_peak=t_peak)
        assert res.t_peak == t_peak
        assert np.allclose(res.amplitudes_at("peak", samples=False), [0.5, 0.3j], atol=1e-8)
        assert np.allclose(res.amplitudes_at(t_peak, samples=False), [0.5, 0.3j], atol=1e-8)
    # Leaving t_peak at its default puts the Gaussian 7 M too early, and the fit no longer matches the data.
    wrong = bayrnr.fit(wf, [(2, 2, 0, 1), gdw], t0=t_peak, T=30, K=1e-6, num_samples=0, lite=True)
    assert not np.allclose(wrong.amplitudes_at(t_peak, samples=False), [0.5, 0.3j], atol=1e-3)
    # t_peak survives saving and loading.
    bayrnr.save(res, tmp_path / "fit.h5")
    assert bayrnr.load(tmp_path / "fit.h5").t_peak == t_peak
