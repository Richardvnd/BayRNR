<p align="center">
  <img src="docs/logo.svg" alt="BayRNR logo: a black hole running along a ringdown" width="520">
</p>

# BayRNR

Bayesian inference of Ringdown in Numerical Relativity

**BayRNR** ("Bay Runner") does fast Bayesian quasinormal-mode (QNM) fitting of numerical-relativity ringdowns, with
Gaussian-process models for the numerical noise. It implements the method of
[Dyer & Moore, arXiv:2510.11783](https://arxiv.org/abs/2510.11783), using JAX for speed. It also uses the same methods as in
[Dyer & Moore, arXiv:2510.13954](https://arxiv.org/abs/2510.13954).

* Analytic Gaussian posteriors on QNM amplitudes, optionally with the remnant mass and spin.
* Bayesian mode **significance**, greedy **mode selection**, and the **mode content** across start times (with the
  figure of arXiv:2510.13954).
* Analytic **evidences and Bayes factors** between linear models.
* **Free-frequency**, **free-mixing** and **power-law-tail** fits (MCMC over the nonlinear parameters, with the
  linear amplitudes marginalised analytically).
* Linear, quadratic and cubic QNMs, constants and custom frequencies.
* Pluggable noise models: least squares (default), white noise estimated from the residual, any covariance you
  supply, or the GP models trained on the SXS CCE catalog.
* Fast **least-squares** fits alongside every Bayesian one (`bayrnr.ls`, JAX): the same results as `qnmfits`,
  vectorised over start times and parameter grids, plus least-squares free-frequency fits.
* Works with `sxs` waveforms, `qnmfits` data, plain time series, dicts or arrays; loads any SXS simulation.
* Results save to and load from HDF5.

## Installation

```bash
pip install bayrnr                 # core
pip install "bayrnr[plot]"         # + matplotlib and corner for plotting
pip install "bayrnr[superrest]"    # + scri, superrest-frame mapping (experimental; tens of GB RAM)
```

From source: `git clone https://github.com/Richardvnd/BayRNR.git && cd BayRNR && pip install -e ".[dev]"`. Requires Python ≥ 3.10.

## Quick start

```python
import bayrnr

# Public SXS Ext-CCE simulation (downloaded and cached on first use); any sxs WaveformModes works too.
wf = bayrnr.load_ext_cce("0001", kind="news")

modes = [(2, 2, n, 1) for n in range(8)]          # (l, m, n, p): p = +1 regular, -1 mirror

# 1. Least squares (qnmfits-compatible) and the Bayesian fit with unit white noise: the posterior mean is the
#    least-squares fit
ls = bayrnr.ls.fit(wf, modes, t0=17, T=100, spherical_modes=[(2, 2)])
res = bayrnr.fit(wf, modes, t0=17, T=100, spherical_modes=[(2, 2)])
print(ls["mismatch"], ls["C"])
print(res.summary())

# 2. Rough uncertainties from the residual, with the remnant mass and spin free
#    (least-squares counterpart: bayrnr.ls.remnant_fit / bayrnr.ls.mismatch_grid)
res = bayrnr.fit(wf, modes, t0=17, spherical_modes=[(2, 2)], K="residual", include_Mf=True, include_chif=True)

# 3. The trained GP noise model of the paper
K = bayrnr.GPNoise.pretrained("0001", kind="news")
res = bayrnr.fit(wf, modes, t0=17, spherical_modes=[(2, 2)], K=K, include_Mf=True, include_chif=True)

res.significance((2, 2, 7, 1))     # Bayesian significance of a mode
res.samples                        # posterior samples [Re C0, Im C0, ..., chif, Mf]
res.quantiles(prior=2)             # amplitude quantiles with a prior flat in |C|
res.p_value                        # posterior predictive check (~0.5 = good fit)
res.mismatch("fit")                # mismatch weighted by the fit's noise covariance (res.mismatch() is unweighted)
```

## The functions

| Bayesian | least squares (`bayrnr.ls`) | what it does |
|---|---|---|
| `bayrnr.fit(data, modes, t0, ...)` | `ls.fit(data, modes, t0, ...)` | linear fit (`t0` may be an array: one batched call for `ls`) |
| `bayrnr.fit(..., include_Mf=True, include_chif=True)` | `ls.remnant_fit`, `ls.mismatch_grid` | remnant mass and spin |
| `bayrnr.fit(data, modes, t0=array)` | `ls.mismatch_t0` | sweeps over the start time |
| `bayrnr.freefrequency(data, free_mode, t0, modes=..., free_mixing=False)` | `ls.freefrequency`, `ls.frequency_grid` | free complex frequency (MCMC / any number of free frequencies) |
| `bayrnr.select(data, candidate_modes, t0, ...)` | | add the most significant candidate mode until none passes `threshold` |
| `bayrnr.map(data, modes, mapped_modes, t0, ...)` | | the mixing of `mapped_modes` is left free (one amplitude per spherical mode) |
| `bayrnr.tail_fit(data, modes, tail_modes, t0, ...)` | | QNMs plus a power-law tail (MCMC) |
| `bayrnr.log_bayes_factor(fit_a, fit_b, amplitude_scale)` | `ls.fit(...)["mismatch"]` | compare models |
| `bayrnr.save(result, path)`, `bayrnr.load(path)` | | save/load any result (HDF5) |
| `bayrnr.load_sxs(name)`, `bayrnr.load_ext_cce(id)` | | load an SXS simulation as a `Waveform` (peak at t = 0, Mf and chif attached) |

All functions take the same core keywords: `T`, `Mf`, `chif`, `K`, `include_Mf`, `include_chif`,
`spherical_modes`, `t0_method`, `mixing`, `seed`.

### Data

Pass an `sxs` `WaveformModes`, a `bayrnr.Waveform`, a dict `{(l, m): array}` with `times=...`, a 2D array with
`times=...` and `spherical_modes=[...]`, or `qnmfits` data. `Mf` and `chif` come from the waveform when it carries
them. To build waveform modes from other formats:

```python
wf = bayrnr.Waveform.from_timeseries(times, h, mode=(2, 2), Mf=0.95, chif=0.69)    # one complex series (or cross=...)
wf = wf.with_mode((3, 2), h32, times=t32)                                          # add a mode, interpolated if needed
wf = bayrnr.Waveform.from_modes({(2, 2): (t1, h22), (3, 2): (t2, h32)}, dt=0.1)    # series on different grids
wf = bayrnr.Waveform.from_qnmfits(best_fit, which="data")                          # qnmfits dict / best-fit output
wf = bayrnr.load_sxs("SXS:BBH:0305", kind="news")                                  # any SXS catalog simulation
wf.to_sxs(), wf.to_qnmfits()                                                       # and back
```

### Modes

| label | meaning |
|---|---|
| `(l, m, n, p)` | Kerr QNM (p = +1 regular, -1 mirror) |
| `(l1, m1, n1, p1, l2, m2, n2, p2)` | quadratic QNM with frequency ω₁ + ω₂ |
| 12 integers | cubic QNM |
| `(l, m)` | constant offset in the (l, m) mode |
| `(l, m, 0.5, -0.08)` | custom fixed frequency ω = 0.5 − 0.08i in the (l, m) mode |

Nonlinear QNMs mix into spherical modes using the **"C" prescription** by default (the Kerr spheroidal harmonic at
the summed frequency). `mixing="BI"`, `"BII"` or `"D"` select the alternatives for quadratic modes; see
`bayrnr.mixing`.

### Noise (`K`)

| `K` | model |
|---|---|
| `None` (default) | unit white noise: the mean is the least-squares fit |
| `"residual"` | white noise with variance estimated from the least-squares residual in each mode |
| number / 1D array / 2D array | white variance / per-sample variances / full covariance, on the data's time grid |
| `{(l, m): ...}` | any of the above per spherical mode |
| `bayrnr.GPNoise.pretrained(id, kind)` | GP trained for SXS:BBH_ExtCCE:`id` (superrest-frame data) |
| `bayrnr.noise.cce_gp(hi_res, lo_res)` | the paper's GP for *any* simulation, from its two highest resolutions |
| `bayrnr.GPNoise(params, kernel)` | your own kernel / parameters |

The default kernel is the paper's (`kernel="GP"`). `GPNoise.pretrained` and `cce_gp` also take
`kernel="GProt"`, an alternative that is better calibrated close to the peak. It is the same GP times
`exp(-i Re(ω) τ)`, so the residual is modelled as a slowly varying phasor rotating at the QNM frequency, with no extra
hyperparameters. When fitting QNMs to the pure resolution residual of the CCE simulations (where every
significance should be uniform), the fraction of modes passing S > 0.9 at t0 = 0 is 0.23 with `GProt` against 0.56
with `GP` (the target is 0.10); from t0 ≈ 20 both are close to correct. On 11 extrapolated SXS simulations
(using `cce_gp` with the CCE hyperparameters) the fractions are 0.05 for `GProt` and 0.18 for `GP`. `GProt` also fits
the residuals better on both catalogs. `kernel="GPcos"` (the same idea with a real cosine) is also
available.

To train your own pooled hyperparameters, see `bayrnr.gp_training`. As in the paper, for **diagonal** covariances
the likelihood inner product is multiplied by the sampling interval (Sec. V of the paper).

### Mode content across start times

`select` with an array of start times returns a `ModeContent` (a list of the per-t0 results) with summaries and the
headline figure of arXiv:2510.13954:

```python
content = bayrnr.select(wf, candidates, t0=np.arange(0, 60, 1.0), K=K, spherical_modes=sph)
print(content.table())                       # where each mode is selected
content.plot()                               # rows by (l, m), overtones fading with n, hatching = mirror also present
content.amplitudes((2, 2, 1, 1), t_ref=0)    # amplitude quantiles at every t0 (NaN where absent), referred to t = 0
content.plot_amplitudes([(2, 2, 0, 1), (2, 2, 1, 1)])
```

With fixed `Mf` and `chif`, mode selection works from the Gram matrix of all candidate modes, so a sweep over many
start times takes seconds.

If the noise model is right, an absent mode passes `threshold=0.9` 10% of the time. But each greedy step keeps the
best of many candidates, and a mode added early is never removed, so spurious modes build up. Two options (off by
default) address this:

* `look_elsewhere=True`: the best of `k` candidates must pass `threshold**(1/k)`, so `1 - threshold` is the chance that
  a step adds a spurious mode;
* `prune=True`: after the forward pass, repeatedly remove the least significant mode while it is below the threshold
  (keeping the overtone ordering and the parents of nonlinear modes).

In injections with known content and an exactly correct noise model, the default settings added 3.3 spurious modes
per fit. `threshold=0.99, look_elsewhere=True, prune=True` added 0.04, with no extra missed modes, and is the
recommended choice for new analyses.

### Evidence

`res.log_evidence(amplitude_scale)` is the exact evidence of the linearised model, with a Gaussian prior of width
`amplitude_scale` on the real and imaginary parts of every amplitude (and flat priors on free `Mf`/`chif`).
`bayrnr.log_bayes_factor(fit_a, fit_b, amplitude_scale)` compares two fits of the same data window and noise model.
As with any Bayes factor, the result depends on the prior width.

### Least squares (`bayrnr.ls`)

`bayrnr.ls` gives the same results as `qnmfits` (to ~1e-12) and evaluates whole sweeps and grids in batched calls:

```python
r = bayrnr.ls.fit(wf, modes, t0=17)                       # dict with the qnmfits keys: C, model, mismatch, ...
mm = bayrnr.ls.mismatch_t0(wf, modes, np.arange(0, 50, 0.1))
grid = bayrnr.ls.mismatch_grid(wf, modes, 17, Mf=Mf_array, chif=chif_array)
eps, Mf_best, chif_best = bayrnr.ls.remnant_fit(wf, modes, 17)
ff = bayrnr.ls.freefrequency(wf, [(2, 2, 0, 1)], np.arange(0, 30, 0.5), modes=other_modes)   # any number of free ω
r = bayrnr.ls.fit(wf, modes, t0=17, K=noise)              # noise-weighted: equals the Bayesian posterior mean
```

It follows the `qnmfits` conventions: `t0_method="geq"` by default (`bayrnr.fit` uses `"closest"`) and the
trapezium-rule mismatch `1 - Re<a|b>/...` (`bayrnr.mismatch` uses `|<a|b>|`). `bayrnr.ls.ringdown_fit`,
`multimode_ringdown_fit`, `mismatch_t0_array`, `mismatch_M_chi_grid`, `calculate_epsilon`, `mismatch_omega_grid`,
`free_frequency_fit`, `mismatch` and `ringdown` take the same arguments as their `qnmfits` namesakes, so
`import bayrnr.ls as qnmfits` works for existing scripts (the time-dependent `dynamic_*` fits are not included).
Free-frequency fits eliminate the amplitudes exactly (variable projection) and optimise the frequencies with exact
JAX derivatives, warm-starting each start time from the previous one.

## Demo

`examples/demo.ipynb` is a short introduction for new users: loading a waveform, fitting, noise models, start-time
sweeps and mode selection, with the least-squares fits shown alongside the Bayesian ones.

## Changes from `bgp_qnm_fits`

BayRNR replaces [`bgp_qnm_fits`](https://github.com/BGP-QNM-FITS/bgp_qnm_fits). It reproduces its posteriors to
~1e-6 relative accuracy, is 25–300× faster, and fixes several bugs.

## Citation

If you use BayRNR, please cite the method paper (arXiv:2510.11783) and, where relevant, the QNM content paper
(arXiv:2510.13954):

```bibtex
@misc{dyer2025quasinormalmodesnumericalrelativity,
      title={Quasinormal modes from numerical relativity with Bayesian inference},
      author={Richard Dyer and Christopher J. Moore},
      year={2025},
      eprint={2510.11783},
      archivePrefix={arXiv},
      primaryClass={gr-qc},
      url={https://arxiv.org/abs/2510.11783},
}

@misc{dyer2025quasinormalmodecontent,
      title={Quasinormal mode content of binary black hole ringdowns},
      author={Richard Dyer and Christopher J. Moore},
      year={2025},
      eprint={2510.13954},
      archivePrefix={arXiv},
      primaryClass={gr-qc},
      url={https://arxiv.org/abs/2510.13954},
}
```

QNM frequencies and mixing coefficients come from the [`qnm`](https://github.com/duetosymmetry/qnm) package
(Stein 2019); please cite it too.

## Authors

Richard Dyer (richard.dyer@ast.cam.ac.uk)
