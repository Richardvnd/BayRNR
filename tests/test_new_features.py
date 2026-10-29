import numpy as np
import pytest

import bayrnr
from bayrnr import kerr, ls

from .conftest import CHIF, MF, T0


def _qnmfits_mismatch(times, a, b):
    """The qnmfits definition, written out."""
    num = np.real(np.trapezoid(a * np.conj(b), x=times))
    return 1 - num / np.sqrt(np.trapezoid(np.abs(a) ** 2, x=times) * np.trapezoid(np.abs(b) ** 2, x=times))


# ----------------------------------------------------------------------------------------------------------------------
# Least squares


def test_ls_single_mode_matches_reference(injection):
    times, h = injection["times"], injection["wf"][(2, 2)]
    modes = [(2, 2, n, 1) for n in range(4)]
    r = ls.ringdown_fit(times, h, modes, MF, CHIF, 12.3)
    mask = (times >= 12.3) & (times < 112.3)
    omega = np.array([kerr.omega(*m, CHIF, MF) for m in modes])
    a = np.exp(-1j * np.outer(times[mask] - 12.3, omega))
    C, res, *_ = np.linalg.lstsq(a, h[mask], rcond=None)
    assert np.allclose(r["C"], C, rtol=1e-9)
    assert np.allclose(r["residual"], res, rtol=1e-8)
    assert r["mismatch"] == pytest.approx(_qnmfits_mismatch(times[mask], a @ C, h[mask]), rel=1e-9)
    assert np.array_equal(r["model_times"], times[mask])
    assert r.mode_labels == [str(m) for m in modes]


def test_ls_multimode_and_sweep_paths_agree(injection):
    wf, modes = injection["wf"], injection["modes"]
    t0s = np.arange(5, 15, 0.7)
    sweep = ls.fit(wf, modes, t0s)
    for t0, r in zip(t0s, sweep):
        single = ls.multimode_ringdown_fit(wf.times, wf.modes, modes, MF, CHIF, t0)
        assert np.allclose(r["C"], single["C"], rtol=1e-8)
        assert r["mismatch"] == pytest.approx(single["mismatch"], rel=1e-8, abs=1e-14)
    # amplitudes referred to t0 recover the injection
    assert np.allclose(ls.fit(wf, modes, T0)["C"], injection["amplitudes"], rtol=1e-3, atol=1e-4)
    mm = ls.mismatch_t0(wf, modes, t0s)
    assert np.allclose(mm, [r["mismatch"] for r in sweep], rtol=1e-8, atol=1e-14)
    # the batched JAX kernel (used for grids) agrees with the sweep path
    win = ls._Windows(wf.times, wf.data_array(wf.spherical_modes), t0s, 100.0, "geq")
    omega, mu = ls._model_terms(bayrnr.modes.parse_modes(modes), wf.spherical_modes, CHIF, MF, "C")
    batched = ls._run_batched(omega[None], mu[None], win.t, win.y, win.w, win.valid, full=False)
    assert np.allclose(batched, mm, rtol=1e-6, atol=1e-13)


def test_ls_cholesky_qr_matches_lstsq():
    rng = np.random.default_rng(0)
    t = np.arange(0, 100, 0.1)
    omega = np.array([kerr.omega(2, 2, n, 1, CHIF, MF) for n in range(10)])
    A = np.exp(-1j * np.outer(t, omega))
    y = A @ (rng.normal(size=10) + 1j) + 1e-6 * rng.normal(size=len(t))
    C0 = np.linalg.lstsq(A, y, rcond=None)[0]
    C, rank = ls._lstsq(A[None], y[None])
    assert np.max(np.abs(np.asarray(C[0]) - C0)) / np.max(np.abs(C0)) < 1e-7 and int(rank[0]) == 10
    A2 = np.column_stack([A[:, :3], A[:, :1]])  # rank deficient: falls back to the minimum-norm solution
    C, rank = ls._lstsq(A2[None], y[None])
    assert np.allclose(np.asarray(C[0]), np.linalg.lstsq(A2, y, rcond=None)[0]) and int(rank[0]) == 3


def test_ls_grids_and_remnant(injection):
    wf, modes = injection["wf"], injection["modes"]
    Mf, chif = np.linspace(0.9, 1.0, 7), np.linspace(0.6, 0.75, 5)
    grid = ls.mismatch_grid(wf, modes, T0, Mf, chif)
    assert grid.shape == (7, 5)
    assert grid[2, 3] == pytest.approx(ls.fit(wf, modes, T0, Mf=Mf[2], chif=chif[3])["mismatch"], rel=1e-6)
    eps, Mf_best, chif_best = ls.remnant_fit(wf, modes, T0, Mf=0.96, chif=0.68)
    assert Mf_best == pytest.approx(MF, abs=1e-3) and chif_best == pytest.approx(CHIF, abs=2e-3)
    assert eps == pytest.approx(np.hypot(Mf_best - 0.96, chif_best - 0.68))
    re, im = np.linspace(0.4, 0.7, 4), np.linspace(-0.3, -0.05, 3)
    og = ls.mismatch_omega_grid(wf.times, wf[(2, 2)], [(2, 2, 1, 1)], MF, CHIF, (0.4, 0.7), (-0.3, -0.05), T0, res=4)
    assert og.shape == (4, 4)
    fg = ls.frequency_grid(wf.select([(2, 2)]), re, im, T0, modes=[(2, 2, 1, 1)], mixing=None)
    assert fg.shape == (3, 4)


def test_ls_free_frequency_recovers_injection(injection):
    wf = injection["wf"]
    w0 = kerr.omega(2, 2, 0, 1, CHIF, MF)
    r = ls.freefrequency(wf, [(2, 2, 0, 1)], [T0, T0 + 1], modes=[(2, 2, 1, 1), (3, 2, 0, 1)])
    for x in r:
        assert x["success"] and abs(x["free_frequencies"][0] - w0) < 1e-4
    nm = ls.free_frequency_fit(wf.times, wf[(2, 2)], 30.0, modes=[(2, 2, 1, 1)], Mf=MF, chif=CHIF)
    assert abs(nm - w0) < 1e-3


# ----------------------------------------------------------------------------------------------------------------------
# Waveform conversion


def test_waveform_conversions(injection):
    times = injection["times"]
    h = injection["wf"][(2, 2)]
    wf = bayrnr.Waveform.from_timeseries(times, h.real, cross=-h.imag, Mf=MF, chif=CHIF)
    assert np.allclose(wf[(2, 2)], h)
    coarse = times[::3]  # ends one sample before times[-1]
    wf2 = wf.select([(2, 2)]).interpolate(times[:-1]).with_mode((3, 2), injection["wf"][(3, 2)][::3], times=coarse)
    assert np.allclose(wf2[(3, 2)][100:-100], injection["wf"][(3, 2)][100:-101], atol=1e-3)
    mixed = bayrnr.Waveform.from_modes({(2, 2): (times, h), (3, 2): (coarse, injection["wf"][(3, 2)][::3])}, dt=0.2)
    assert np.allclose(np.diff(mixed.times), 0.2) and mixed.times[-1] <= coarse[-1]
    assert isinstance(bayrnr.as_waveform({(2, 2): (times, h)}), bayrnr.Waveform)
    with pytest.raises(ValueError):
        wf.with_mode((3, 3), h[:10], times=times[-10:] + 100)

    best_fit = ls.fit(injection["wf"], injection["modes"], T0)
    back = bayrnr.Waveform.from_qnmfits(best_fit, which="model", Mf=MF, chif=CHIF)
    assert back.spherical_modes == injection["sph"] and np.array_equal(back.times, best_fit["model_times"])
    assert bayrnr.as_waveform(best_fit).spherical_modes == injection["sph"]
    t, d = injection["wf"].to_qnmfits()
    assert np.array_equal(t, times) and set(d) == set(injection["sph"])

    sxs_wf = injection["wf"].to_sxs()
    assert sxs_wf.ell_min == 2 and sxs_wf.ell_max == 3
    again = bayrnr.Waveform.from_sxs(sxs_wf)
    assert np.allclose(again[(3, 2)], injection["wf"][(3, 2)]) and np.all(again[(2, 0)] == 0)
    assert again.kind == "strain"


# ----------------------------------------------------------------------------------------------------------------------
# Mode content, evidence, I/O


@pytest.fixture
def content(injection):
    candidates = [(2, 2, n, 1) for n in range(3)] + [(3, 2, 0, 1), (2, 2, 0, -1)]
    return bayrnr.select(injection["wf"], candidates, np.arange(8, 14, 2.0), K=injection["sigma"] ** 2,
                         num_samples=500, progress_bar=False)  # fmt: skip


def test_mode_content(content, injection):
    assert isinstance(content, bayrnr.ModeContent) and isinstance(content, list) and len(content) == 3
    assert set(map(tuple, injection["modes"])) <= set(content.modes)
    assert content.presence([(2, 2, 0, 1)]).all()
    amp = content.amplitudes((2, 2, 1, 1), t_ref=T0, quantiles=(0.05, 0.5, 0.95))
    assert amp.shape == (3, 3) and np.allclose(amp[1], abs(injection["amplitudes"][1]), rtol=1e-3)
    assert "(2,2,0,+)" in content.table()
    import matplotlib

    matplotlib.use("Agg")
    content.plot()
    content.plot_amplitudes([(2, 2, 0, 1)])


def test_select_fast_path_matches_fit(injection):
    candidates = [(2, 2, n, 1) for n in range(3)] + [(3, 2, 0, 1)]
    sel = bayrnr.select(injection["wf"], candidates, T0, K=injection["sigma"] ** 2, final_fit=False)
    added = [h for h in sel.history if h["added"]]
    last = added[-1]
    fit = bayrnr.fit(injection["wf"], sel.modes, T0, K=injection["sigma"] ** 2, num_samples=0)
    assert fit.significance(last["best"], log=True) == pytest.approx(last["log_significance"], rel=1e-6, abs=1e-9)


def test_evidence_matches_numerical_integral():
    times = np.arange(0, 30, 0.5)
    w = kerr.omega(2, 2, 0, 1, CHIF, MF)
    rng = np.random.default_rng(3)
    sigma = 0.3
    noise = sigma * (rng.normal(size=times.size) + 1j * rng.normal(size=times.size))
    h = (0.8 - 0.4j) * np.exp(-1j * w * times) + noise
    wf = bayrnr.Waveform(times, {(2, 2): h}, Mf=MF, chif=CHIF)
    res = bayrnr.fit(wf, [(2, 2, 0, 1)], 0.0, T=30, K=sigma**2, num_samples=0, t0_method="geq")
    scale = 2.0
    factor = (res.times[-1] - res.times[0]) / len(res.times)
    basis = kerr.mu(2, 2, 2, 2, 0, 1, CHIF) * np.exp(-1j * w * (res.times - res.t0))
    x = np.linspace(-3, 3, 601)
    re, im = np.meshgrid(x, x, indexing="ij")
    C = (re + 1j * im)[..., None]
    chi2 = factor * np.sum(np.abs(res.data[0] - C * basis) ** 2, axis=-1) / sigma**2
    log_prior = -(re**2 + im**2) / (2 * scale**2) - np.log(2 * np.pi * scale**2)
    integrand = np.exp(-0.5 * chi2 + log_prior)
    numeric = np.log(np.trapezoid(np.trapezoid(integrand, x, axis=1), x))
    assert res.log_evidence(scale) == pytest.approx(numeric, abs=1e-6)

    two = bayrnr.fit(wf, [(2, 2, 0, 1), (2, 2, 1, 1)], 0.0, T=30, K=sigma**2, num_samples=0, t0_method="geq")
    assert bayrnr.log_bayes_factor(res, two, scale) > 0  # the injected single mode is preferred
    other = bayrnr.fit(wf, [(2, 2, 0, 1)], 1.0, T=30, K=sigma**2, num_samples=0)
    with pytest.raises(ValueError):
        bayrnr.log_bayes_factor(res, other, scale)


def test_save_load_roundtrip(tmp_path, injection, content):
    fit = bayrnr.fit(injection["wf"], injection["modes"], T0, K=injection["sigma"] ** 2, num_samples=200,
                     include_chif=True)  # fmt: skip
    path = tmp_path / "fit.h5"
    bayrnr.save(fit, path)
    back = bayrnr.load(path)
    assert np.array_equal(back.samples, fit.samples) and back.mode_names == fit.mode_names
    assert back.significances() == fit.significances() and back.p_value == fit.p_value
    assert back.log_evidence(3.0) == fit.log_evidence(3.0)
    assert isinstance(back.noise, str)

    bayrnr.save(content, tmp_path / "content.h5")
    mc = bayrnr.load(tmp_path / "content.h5")
    assert isinstance(mc, bayrnr.ModeContent) and mc.modes == content.modes
    assert np.allclose(mc.amplitudes((2, 2, 0, 1)), content.amplitudes((2, 2, 0, 1)))
    assert mc[0].history == content[0].history

    many = ls.fit(injection["wf"], injection["modes"], [T0, T0 + 1])
    bayrnr.save({"ls": many, "label": "test", "t0": (1, 2.5)}, tmp_path / "ls.h5")
    out = bayrnr.load(tmp_path / "ls.h5")
    assert out["label"] == "test" and out["t0"] == (1, 2.5)
    assert np.array_equal(out["ls"][1]["model"][(3, 2)], many[1]["model"][(3, 2)])


@pytest.mark.slow
def test_save_load_mcmc(tmp_path, injection):
    r = bayrnr.freefrequency(injection["wf"], (2, 2, 0, 1), T0, modes=[(2, 2, 1, 1)], K=injection["sigma"] ** 2,
                             nsteps=60, nwalkers=12, progress_bar=False)  # fmt: skip
    bayrnr.save(r, tmp_path / "mcmc.h5")
    back = bayrnr.load(tmp_path / "mcmc.h5")
    assert np.array_equal(back.samples, r.samples) and back.summary() == r.summary()
    assert back.sampler.get_chain().shape == r.sampler.get_chain().shape
    with pytest.raises(ValueError):
        back.joint_samples()
