<p align="center">
  <img src="docs/logo.svg" alt="BayRNR logo: a black hole running along a ringdown" width="520">
</p>

# BayRNR

Bayesian inference of Ringdown in Numerical Relativity

**BayRNR** ("Bay Runner") does fast Bayesian quasinormal-mode (QNM) fitting of numerical-relativity ringdowns, with
Gaussian-process models for the numerical noise. It implements the method of
[Dyer & Moore, arXiv:2510.11783](https://arxiv.org/abs/2510.11783) and the mode-content analysis of
[Dyer & Moore, arXiv:2510.13954](https://arxiv.org/abs/2510.13954), using JAX for speed.

* Analytic Gaussian posteriors on QNM amplitudes, optionally with the remnant mass and spin.
* Bayesian mode significance, greedy mode selection and the mode content across start times.
* Free-frequency, free-mixing and power-law-tail fits.
* Linear, quadratic and cubic QNMs, constants and custom frequencies.
* Mixing prescriptions for nonlinear QNMs: C (default), BI, BII and D, set per call (`mixing="BI"`) or for the
  whole session (`bayrnr.set_mixing("BI")`).
* Noise models: white noise, any covariance you supply, or the GP models trained on the SXS CCE catalog, for any
  SXS simulation.
* Importance reweighting of the posterior samples (e.g. to change the prior).
* Fast least-squares fits (`bayrnr.ls`), compatible with `qnmfits`.
* Works with `sxs` waveforms, `qnmfits` data, plain time series, dicts or arrays; results save to HDF5.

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

wf = bayrnr.load_ext_cce("0001", kind="news")      # SXS Ext-CCE simulation (downloaded and cached)
modes = [(2, 2, n, 1) for n in range(8)]          # (l, m, n, p): p = +1 regular, -1 mirror

K = bayrnr.GPNoise.pretrained("0001", kind="news")                 # the trained GP noise model
res = bayrnr.fit(wf, modes, t0=17, spherical_modes=[(2, 2)], K=K, include_Mf=True, include_chif=True)

print(res.summary())
res.significance((2, 2, 7, 1))     # Bayesian significance of a mode
res.samples                        # posterior samples [Re C0, Im C0, ..., chif, Mf]
res.quantiles()                    # amplitude quantiles
res.p_value                        # posterior predictive check

ls = bayrnr.ls.fit(wf, modes, t0=17, spherical_modes=[(2, 2)])    # least-squares fit, for comparison
```

## The functions

| Bayesian | least squares (`bayrnr.ls`) | what it does |
|---|---|---|
| `bayrnr.fit(data, modes, t0, ...)` | `ls.fit` | linear fit (`t0` may be an array) |
| `bayrnr.fit(..., include_Mf=True, include_chif=True)` | `ls.remnant_fit`, `ls.mismatch_grid` | remnant mass and spin |
| `bayrnr.freefrequency(data, free_mode, t0, modes=...)` | `ls.freefrequency` | free complex frequency |
| `bayrnr.select(data, candidate_modes, t0, ...)` | | mode selection |
| `bayrnr.map(data, modes, mapped_modes, t0, ...)` | | free mixing for `mapped_modes` |
| `bayrnr.tail_fit(data, modes, tail_modes, t0, ...)` | | QNMs plus a power-law tail |
| `res.reweight(log_weights)` | | importance-reweight the posterior samples |
| `bayrnr.save(result, path)`, `bayrnr.load(path)` | | save/load any result (HDF5) |
| `bayrnr.load_sxs(name)`, `bayrnr.load_ext_cce(id)` | | load an SXS simulation (peak at t = 0, Mf and chif attached) |

All functions take the same core keywords: `T`, `Mf`, `chif`, `K`, `include_Mf`, `include_chif`,
`spherical_modes`, `t0_method`, `mixing`, `seed`.

### Data

Pass an `sxs` `WaveformModes`, a `bayrnr.Waveform`, a dict `{(l, m): array}` with `times=...`, a 2D array with
`times=...` and `spherical_modes=[...]`, or `qnmfits` data. `Mf` and `chif` come from the waveform when it carries
them.

```python
wf = bayrnr.Waveform.from_timeseries(times, h, mode=(2, 2), Mf=0.95, chif=0.69)
wf = bayrnr.Waveform.from_modes({(2, 2): (t1, h22), (3, 2): (t2, h32)}, dt=0.1)
wf = bayrnr.load_sxs("SXS:BBH:0305", kind="news")
```

### Modes

| label | meaning |
|---|---|
| `(l, m, n, p)` | Kerr QNM (p = +1 regular, -1 mirror) |
| `(l1, m1, n1, p1, l2, m2, n2, p2)` | quadratic QNM with frequency ω₁ + ω₂ |
| 12 integers | cubic QNM |
| `(l, m)` | constant offset in the (l, m) mode |
| `(l, m, 0.5, -0.08)` | custom fixed frequency ω = 0.5 − 0.08i in the (l, m) mode |

Nonlinear QNMs mix into spherical modes using prescription C (the Kerr spheroidal harmonic at the summed
frequency). BI, BII and D are also available for quadratic modes; see `bayrnr.mixing`.

### Noise (`K`)

| `K` | model |
|---|---|
| `None` (default) | unit white noise: the mean is the least-squares fit |
| `"residual"` | white noise with variance estimated from the least-squares residual in each mode |
| number / 1D array / 2D array | white variance / per-sample variances / full covariance |
| `{(l, m): ...}` | any of the above per spherical mode |
| `bayrnr.GPNoise.pretrained(id, kind)` | the GP trained for SXS:BBH_ExtCCE:`id` (superrest-frame data) |
| `bayrnr.noise.cce_gp(hi_res, lo_res)` | the GP for any simulation, from its two highest resolutions |
| `bayrnr.noise.sxs_gp(name, kind)` | the same, loading the two highest resolutions of an SXS catalog simulation |

The GP functions take `kernel="GP"` (the kernel of the paper, default) or `kernel="GProt"`, an alternative that
models the residual as a slowly varying phasor rotating at the QNM frequency. Pooled hyperparameters can be
retrained with `bayrnr.gp_training`.

### Mode content

`select` with an array of start times returns the mode content of arXiv:2510.13954:

```python
content = bayrnr.select(wf, candidates, t0=np.arange(0, 60, 1.0), K=K, spherical_modes=sph,
                        candidate_type="prograde_sequential")
print(content.table())
content.plot()
```

### Reweighting

`res.reweight(log_weights)` returns the result with its samples importance-resampled, e.g. to a prior flat in
the amplitudes, `res.reweight(lambda r: -np.sum(np.log(r.amplitudes), axis=1))`. A warning is issued when the
effective number of samples becomes too small.

## Demo

`examples/demo.ipynb` is a short introduction: loading a waveform, fitting, noise models, start-time sweeps and mode
selection.

## Relation to `bgp_qnm_fits`

BayRNR is the successor to [`bgp_qnm_fits`](https://github.com/BGP-QNM-FITS/bgp_qnm_fits), the code used for the
two papers. It reproduces its posteriors to ~1e-6 relative accuracy and is 25–300× faster.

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
