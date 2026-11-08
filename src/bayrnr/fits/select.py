"""Greedy, significance-based selection of the QNM content of a ringdown: :func:`select`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from .. import _config, core
from .._config import BayRNRWarning
from ..content import ModeContent
from ..modes import parse_modes
from ..results import FitResult, significance_from_gaussian
from ._common import (
    check_mixing,
    check_visible,
    hidden_modes,
    linear_posterior,
    logger,
    progress,
    resolve_inputs,
    t0_list,
    window_for,
)
from .linear import fit as linear_fit

__all__ = ["select", "SelectResult"]


@dataclass
class SelectResult:
    """Outcome of :func:`select`.

    Attributes
    ----------
    modes : list
        The selected mode labels (initial modes first, then in the order they were added).
    history : list of dict
        One entry per iteration: the mode added (or the best rejected candidate), its significance and the
        significance of every candidate considered.
    fit : FitResult or None
        A full :func:`bayrnr.fit` with the selected modes (if ``final_fit=True``).
    """

    t0: float
    modes: list
    history: list = field(default_factory=list)
    fit: FitResult | None = None

    def __repr__(self):
        return f"<SelectResult t0={self.t0:g}: {len(self.modes)} modes {self.modes}>"


def _next_candidates(current, candidates, n_included, candidate_type, n_max):
    """Candidates eligible to be added next, given the modes already in the model."""
    current_labels = {m.label for m in current}
    candidate_labels = {m.label for m in candidates}
    eligible = []

    def add(mode):
        if mode.label not in current_labels and mode.label not in {e.label for e in eligible}:
            eligible.append(mode)

    linear = [m for m in candidates if m.kind == "qnm"]
    for mode in linear:
        l, m, n, p = mode.components[0]
        if candidate_type == "all":
            add(mode)
        elif candidate_type == "sequential" or (candidate_type == "prograde_sequential" and m == 0):
            # overtones of each (l, m, p) branch are added in order
            if n == n_included.get((l, m, p), -1) + 1 and n <= n_max:
                add(mode)
        elif candidate_type == "prograde_sequential":
            prograde = p == np.sign(m)
            if not prograde:
                add(mode)  # retrograde overtones may enter in any order
            elif n == n_included.get((l, m, p), -1) + 1 and n <= n_max:
                add(mode)
        else:
            raise ValueError("candidate_type must be 'sequential', 'prograde_sequential' or 'all'.")

    for mode in candidates:
        if mode.kind == "nonlinear":
            parents_are_candidates = all(c in candidate_labels for c in mode.components)
            if not parents_are_candidates or all(c in current_labels for c in mode.components):
                add(mode)
        elif mode.kind in ("constant", "custom", "gdw"):
            add(mode)
    return eligible


def _select_one(inputs, initial, candidates, t0, T, K, include_chif, include_Mf, t0_method, mixing, threshold,
                candidate_type, n_max, look_elsewhere=False, prune=False):  # fmt: skip
    all_modes = list(initial) + [m for m in candidates if m.label not in {i.label for i in initial}]
    terms_all = core.build_terms(all_modes, inputs.spherical_modes, inputs.chif, inputs.Mf, mixing)
    check_visible(core.build_terms(initial, inputs.spherical_modes, inputs.chif, inputs.Mf, mixing,
                                   derivatives=False), inputs.spherical_modes)  # fmt: skip
    hidden = {m.label for m in hidden_modes(terms_all)}
    if hidden:
        # Candidates that live only in spherical modes that are not fitted can never be measured: drop them.
        keep = [p for p, m in enumerate(all_modes) if m.label not in hidden]
        all_modes = [all_modes[p] for p in keep]
        candidates = [m for m in candidates if m.label not in hidden]
        terms_all = core.Terms(
            all_modes, [None] * len(all_modes), terms_all.omega[keep], terms_all.domega_dchi[keep],
            terms_all.domega_dM[keep], terms_all.mu[:, keep], terms_all.dmu_dchi[:, keep], terms_all.chif,
            terms_all.Mf,
        )  # fmt: skip
    # One noise model for every trial, so that candidates are compared on the same footing. With K="residual" it is
    # estimated from a least-squares fit with every initial and candidate mode.
    window, _ = window_for(inputs, terms_all, t0, T, t0_method, K)
    # Bases and their whitened versions for every mode are computed once and re-used by every trial model.
    B_all = core.bases(window, terms_all)
    W_all = tuple(np.asarray(window.whiten_bases(x)) for x in B_all)
    B_all = tuple(np.asarray(x) for x in B_all)
    Wd = window.whiten(window.data)
    index = {m.label: p for p, m in enumerate(all_modes)}
    fixed_remnant = not (include_chif or include_Mf)
    if fixed_remnant:
        # With fixed (Mf, chif) the model is linear in the amplitudes, so the posterior of any subset of modes
        # follows from the whitened Gram matrix of all of them: no trial needs to touch the time series.
        W0 = W_all[0].reshape(-1, W_all[0].shape[1], W_all[0].shape[2])
        gram = window.factor * np.einsum("spn,sqn->pq", np.conj(W0), W0)
        proj = window.factor * np.einsum("spn,sn->p", np.conj(W0), np.asarray(Wd))

    def trial_fixed(idx):
        G, g = gram[np.ix_(idx, idx)], proj[idx]
        k = len(idx)
        F = np.empty((2 * k, 2 * k))
        F[0::2, 0::2] = F[1::2, 1::2] = G.real
        F[0::2, 1::2] = -G.imag
        F[1::2, 0::2] = G.imag
        b = np.empty(2 * k)
        b[0::2], b[1::2] = g.real, g.imag
        # Equilibrate (unit diagonal) before solving: overtone columns differ in norm by many orders of magnitude.
        d = 1 / np.sqrt(np.diag(F))
        Fs = d[:, None] * F * d[None, :]
        vals, vecs = np.linalg.eigh(Fs)
        mean = d * (vecs @ ((vecs.T @ (d * b)) / vals))
        if vals[0] * d.min() ** -2 < _config.FISHER_EIGENVALUE_FLOOR:  # match the regularisation of the full fit
            vals_F, vecs_F = np.linalg.eigh(F)
            return mean, (vecs_F / np.maximum(vals_F, _config.FISHER_EIGENVALUE_FLOOR)) @ vecs_F.T
        return mean, (d[:, None] * vecs / vals) @ (vecs.T * d[None, :])

    def trial(modes):
        idx = np.asarray([index[m.label] for m in modes])
        if fixed_remnant:
            return trial_fixed(idx)
        terms = core.Terms(
            [terms_all.modes[i] for i in idx.tolist()],
            [None] * len(modes),
            terms_all.omega[idx],
            terms_all.domega_dchi[idx],
            terms_all.domega_dM[idx],
            terms_all.mu[:, idx],
            terms_all.dmu_dchi[:, idx],
            terms_all.chif,
            terms_all.Mf,
        )
        B = tuple(jnp.asarray(x[:, idx]) for x in B_all)
        W = tuple(jnp.asarray(x[:, idx]) for x in W_all)
        lin = linear_posterior(window, terms, include_chif, include_Mf, B=B, W=W, Wd=Wd)
        return np.asarray(lin.mean), np.asarray(lin.cov)

    n_included = {}
    for mode in initial:
        if mode.kind == "qnm":
            l, m, n, p = mode.components[0]
            n_included[(l, m, p)] = max(n, n_included.get((l, m, p), -1))

    current = list(initial)
    history = []
    log_threshold = np.log(threshold)
    while True:
        eligible = _next_candidates(current, candidates, n_included, candidate_type, n_max)
        if not eligible:
            logger.info("select: no more candidate modes to add")
            break
        scores = []
        for mode in eligible:
            mean, cov = trial(current + [mode])
            p = len(current)
            idx = [2 * p, 2 * p + 1]
            _, log_s, b2 = significance_from_gaussian(mean[idx], cov[np.ix_(idx, idx)])
            scores.append((b2, log_s, mode))
        best_b2, best_log_s, best = max(scores, key=lambda x: x[0])
        # Look-elsewhere correction: the best of k candidates must pass threshold**(1/k), so that the chance that
        # *any* absent candidate passes at this step is 1 - threshold (the significance of an absent mode is
        # uniformly distributed when the noise model is right).
        step_log_threshold = log_threshold / len(scores) if look_elsewhere else log_threshold
        entry = {
            "candidates": {str(m): float(np.exp(ls)) for _, ls, m in scores},
            "best": best.label,
            "significance": float(np.exp(best_log_s)),
            "log_significance": float(best_log_s),
            "threshold": float(np.exp(step_log_threshold)),
        }
        if best_log_s < step_log_threshold:
            entry["added"] = False
            history.append(entry)
            logger.info("select: stopping; best candidate %s has significance %.4g", best, np.exp(best_log_s))
            break
        entry["added"] = True
        history.append(entry)
        current.append(best)
        logger.info("select: adding %s (significance %.6g)", best, np.exp(best_log_s))
        if best.kind == "qnm":
            l, m, n, p = best.components[0]
            n_included[(l, m, p)] = max(n, n_included.get((l, m, p), -1))
    if prune:
        initial_labels = {m.label for m in initial}
        while True:
            removable = [m for m in current if m.label not in initial_labels
                         and _removable(m, current, candidate_type)]  # fmt: skip
            if not removable:
                break
            mean, cov = trial(current)
            scores = []
            for mode in removable:
                p = current.index(mode)
                idx = [2 * p, 2 * p + 1]
                _, log_s, _ = significance_from_gaussian(mean[idx], cov[np.ix_(idx, idx)])
                scores.append((log_s, mode))
            worst_log_s, worst = min(scores, key=lambda x: x[0])
            if worst_log_s >= log_threshold:
                break
            current.remove(worst)
            history.append({"best": worst.label, "significance": float(np.exp(worst_log_s)),
                            "log_significance": float(worst_log_s), "threshold": float(threshold),
                            "added": False, "removed": True})  # fmt: skip
            logger.info("select: pruning %s (significance %.4g in the selected model)", worst, np.exp(worst_log_s))
    return current, history


def _removable(mode, current, candidate_type):
    """Whether pruning may drop ``mode`` without breaking the candidate rules for what remains."""
    for other in current:
        if other.kind == "nonlinear" and mode.label in other.components:
            return False  # a parent of a nonlinear mode in the model
    if mode.kind != "qnm" or candidate_type == "all":
        return True
    l, m, n, p = mode.components[0]
    if candidate_type == "prograde_sequential" and m != 0 and p != np.sign(m):
        return True  # retrograde overtones may be present in any order
    # sequential branches: only the highest overtone of its (l, m, p) branch may go
    return not any(o.kind == "qnm" and o.components[0][:2] == (l, m) and o.components[0][3] == p
                   and o.components[0][2] > n for o in current)  # fmt: skip


def select(
    data,
    candidate_modes,
    t0,
    T: float = 100.0,
    *,
    modes=(),
    threshold: float = 0.9999,
    look_elsewhere: bool = False,
    prune: bool = False,
    candidate_type: str = "sequential",
    n_max: int = 6,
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
    final_fit: bool = True,
    seed: int = 0,
    progress_bar: bool = True,
    t_peak: float = 0.0,
    **fit_kwargs,
):
    """Build up the mode content of the model one mode at a time, keeping modes that are significant.

    At each step every eligible candidate is tried in turn; the one with the largest significance (App. B of
    arXiv:2510.11783) is added if its significance exceeds ``threshold``, otherwise the search stops.

    Parameters
    ----------
    candidate_modes : list
        Modes that may be added (any kind; see :mod:`bayrnr.modes`).
    modes : list, optional
        Modes that are always in the model (the search starts from these).
    threshold : float
        Minimum significance S (between 0 and 1) for a mode to be added. The default 0.9999 (a ~4 sigma detection) is
        the value used in arXiv:2510.13954.
    look_elsewhere : bool
        Correct the threshold for the number of candidates tried at each step: the best of ``k`` eligible candidates
        must exceed ``threshold**(1/k)``. Without the correction, an absent mode passes a single test with
        probability ``1 - threshold``, but the best of ``k`` absent candidates passes with probability
        ``1 - threshold**k`` (about 65% for ``threshold=0.9`` and ten candidates). With it, ``1 - threshold`` is the
        chance that a step adds a spurious mode.
    prune : bool
        After the forward search, repeatedly remove the least significant mode of the selected model while its
        significance is below ``threshold`` (respecting the candidate rules). Greedy forward selection never
        revisits a mode, so one added early (e.g. a highly damped mirror overtone soaking up signal from
        overtones not yet in the model) stays even when later additions make it redundant.
    candidate_type : {"sequential", "prograde_sequential", "all"}
        ``"sequential"``: overtones of each (l, m, p) branch must be added in order (n = 0, 1, 2, ...).
        ``"prograde_sequential"``: as sequential for prograde modes, retrograde overtones may be added in any order.
        ``"all"``: any candidate may be added at any time.
        Nonlinear QNMs become eligible once all their (candidate) parents are in the model; constants and custom
        frequencies are always eligible.
    n_max : int
        Highest overtone index considered by the sequential rules.
    final_fit : bool
        Also return a full :func:`bayrnr.fit` of the selected modes.
    **fit_kwargs
        Further arguments for the final fit (e.g. ``num_samples``).

    Other parameters are as in :func:`bayrnr.fit`. Returns a :class:`SelectResult`, or for an array of t0 a
    :class:`bayrnr.ModeContent` (a list of SelectResult with summaries and the mode-content plot).
    """
    inputs = resolve_inputs(data, times, Mf, chif, kind, spherical_modes, t_peak)
    initial = parse_modes(modes)
    candidates = parse_modes(candidate_modes)
    if not candidates:
        raise ValueError("Give at least one candidate mode.")
    if not 0 < threshold < 1:
        raise ValueError("threshold is a significance and must lie between 0 and 1.")
    mixing = check_mixing(mixing, initial + candidates)
    probe = core.build_terms(candidates, inputs.spherical_modes, inputs.chif, inputs.Mf, mixing, derivatives=False)
    hidden = [str(m) for m in hidden_modes(probe)]
    if hidden:
        warnings.warn(f"Candidate modes {hidden} do not appear in any of the fitted spherical modes "
                      f"{inputs.spherical_modes} and are ignored.", BayRNRWarning, stacklevel=2)  # fmt: skip
    t0s, single = t0_list(t0)
    results = []
    for i, t in progress(list(enumerate(t0s)), progress_bar, "selecting"):
        chosen, history = _select_one(inputs, initial, candidates, t, T, K, include_chif, include_Mf, t0_method,
                                      mixing, threshold, candidate_type, n_max, look_elsewhere, prune)  # fmt: skip
        result = SelectResult(t0=t, modes=[m.label for m in chosen], history=history)
        if final_fit and chosen:
            result.fit = linear_fit(
                inputs.waveform, [m.label for m in chosen], t, T, Mf=inputs.Mf, chif=inputs.chif, K=K,
                include_Mf=include_Mf, include_chif=include_chif, spherical_modes=inputs.spherical_modes,
                t0_method=t0_method, mixing=mixing, seed=seed + i, progress_bar=False, t_peak=inputs.t_peak,
                **fit_kwargs,
            )  # fmt: skip
        results.append(result)
    return results[0] if single else ModeContent(results)
