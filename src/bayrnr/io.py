"""Saving and loading results (HDF5): :func:`save` and :func:`load`.

Supported: :class:`FitResult`, :class:`SelectResult`, :class:`ModeContent`, :class:`MCMCResult`, least-squares
results (:class:`bayrnr.ls.LSResult`), and lists or dicts of these. Files are plain HDF5 and can also be inspected with
``h5py``.

What is not stored: the noise model of a fit is kept only as its description (``result.noise`` becomes a string),
and its covariance matrix only if ``noise_covariance=True`` (it can be large). An :class:`MCMCResult` is saved
without the emcee sampler object and the linear-model internals: samples, chain, log-probabilities, data and summaries
are restored, but :meth:`MCMCResult.joint_samples` and :meth:`MCMCResult.map_model` need the original object.
"""

from __future__ import annotations

import ast
import json

import h5py
import numpy as np

from .content import ModeContent
from .core import Terms
from .fits.nonlinear import MCMCResult
from .fits.select import SelectResult
from .ls import LSResult
from .modes import parse_mode
from .results import FitResult

__all__ = ["save", "load"]

_FORMAT = 1


# ----------------------------------------------------------------------------------------------------------------------
# Result classes <-> plain structures


_FIT_FIELDS = (
    "t0", "t_peak", "T", "kind", "spherical_modes", "param_names", "include_chif", "include_Mf", "chif_ref", "Mf_ref",
    "times", "data", "reference_params", "reference_amplitudes", "fisher", "b", "mean", "covariance", "samples",
    "model", "model_nonlinear", "xi2", "xi2_reference", "p_values", "mixing", "chi2_reference", "extra",
)  # fmt: skip


def _fit_state(fit: FitResult, noise_covariance: bool) -> dict:
    t = fit.terms
    state = {k: getattr(fit, k) for k in _FIT_FIELDS}
    state["noise"] = str(fit.noise)
    state["noise_covariance"] = np.asarray(fit.noise_covariance) if noise_covariance else None
    state["terms"] = {
        "modes": [m.label for m in t.modes],
        "targets": list(t.targets),
        **{k: getattr(t, k) for k in ("omega", "domega_dchi", "domega_dM", "mu", "dmu_dchi", "chif", "Mf")},
    }
    return state


def _fit_from_state(state: dict) -> FitResult:
    t = dict(state.pop("terms"))
    t["modes"] = [parse_mode(m) for m in t["modes"]]
    t["targets"] = [None if x is None else tuple(x) for x in t["targets"]]
    state["terms"] = Terms(**t)
    return FitResult(**state)


class _SavedSampler:
    """Stand-in for the emcee sampler of a loaded :class:`MCMCResult`."""

    def __init__(self, chain, log_prob, acceptance_fraction):
        self._chain, self._log_prob = chain, log_prob
        self.acceptance_fraction = acceptance_fraction

    def get_chain(self, discard=0, thin=1, flat=False):
        c = self._chain[discard::thin]
        return c.reshape(-1, c.shape[-1]) if flat else c

    def get_log_prob(self, discard=0, thin=1, flat=False):
        lp = self._log_prob[discard::thin]
        return lp.reshape(-1) if flat else lp


def _mcmc_state(r: MCMCResult) -> dict:
    s = r.sampler
    return {
        "t0": r.t0, "T": r.T, "samples": r.samples, "param_names": r.param_names, "bounds": r.bounds,
        "burn_in": r.burn_in, "linear_param_names": r.linear_param_names, "description": r.description,
        "times": r.times, "data": r.data, "chain": np.asarray(s.get_chain()), "log_prob": np.asarray(s.get_log_prob()),
        "acceptance_fraction": np.asarray(s.acceptance_fraction),
    }  # fmt: skip


def _mcmc_from_state(s: dict) -> MCMCResult:
    sampler = _SavedSampler(s["chain"], s["log_prob"], s["acceptance_fraction"])
    r = MCMCResult(t0=s["t0"], T=s["T"], samples=s["samples"], param_names=s["param_names"], bounds=s["bounds"],
                   sampler=sampler, burn_in=s["burn_in"], lin=None, extra_fn=None,
                   linear_names=s["linear_param_names"], description=s["description"])  # fmt: skip
    r._saved = {"times": s["times"], "data": s["data"]}
    return r


def _encode(obj, opts):
    """(class tag, plain state) for result objects, else None."""
    if isinstance(obj, FitResult):
        return "FitResult", _fit_state(obj, opts["noise_covariance"])
    if isinstance(obj, ModeContent):
        return "ModeContent", list(obj)
    if isinstance(obj, SelectResult):
        return "SelectResult", {"t0": obj.t0, "modes": obj.modes, "history": obj.history, "fit": obj.fit}
    if isinstance(obj, MCMCResult):
        return "MCMCResult", _mcmc_state(obj)
    if isinstance(obj, LSResult):
        return "LSResult", dict(obj)
    return None


def _decode(tag, state):
    if tag == "FitResult":
        return _fit_from_state(state)
    if tag == "ModeContent":
        return ModeContent(state)
    if tag == "SelectResult":
        return SelectResult(t0=state["t0"], modes=[tuple(m) for m in state["modes"]], history=state["history"],
                            fit=state["fit"])  # fmt: skip
    if tag == "MCMCResult":
        return _mcmc_from_state(state)
    if tag == "LSResult":
        return LSResult(state)
    raise ValueError(f"Unknown result type {tag!r} in file.")


# ----------------------------------------------------------------------------------------------------------------------
# Plain structures <-> HDF5


def _write(group, name, obj, opts):
    encoded = _encode(obj, opts)
    if encoded is not None:
        sub = group.create_group(name)
        sub.attrs["class"] = encoded[0]
        _write(sub, "state", encoded[1], opts)
        return
    if obj is None:
        group.create_group(name).attrs["type"] = "none"
    elif isinstance(obj, dict):
        sub = group.create_group(name)
        sub.attrs["type"] = "dict"
        keys = list(obj)
        sub.attrs["keys"] = json.dumps([repr(k) for k in keys])
        for i, k in enumerate(keys):
            _write(sub, str(i), obj[k], opts)
    elif isinstance(obj, (list, tuple)):
        sub = group.create_group(name)
        sub.attrs["type"] = "tuple" if isinstance(obj, tuple) else "list"
        for i, x in enumerate(obj):
            _write(sub, str(i), x, opts)
    elif isinstance(obj, str):
        group.create_dataset(name, data=obj).attrs["type"] = "str"
    elif isinstance(obj, (bool, int, float, complex)):
        group.create_dataset(name, data=obj).attrs["type"] = type(obj).__name__
    else:
        arr = np.asarray(obj)
        if arr.dtype == object:
            raise TypeError(f"Cannot save object of type {type(obj).__name__}.")
        kw = {"compression": "gzip", "compression_opts": 4} if arr.size > 1024 else {}
        group.create_dataset(name, data=arr, **kw).attrs["type"] = "array" if arr.ndim else "scalar"


def _read(node):
    if "class" in node.attrs:
        return _decode(node.attrs["class"], _read(node["state"]))
    kind = node.attrs["type"]
    if kind == "none":
        return None
    if kind == "dict":
        keys = [ast.literal_eval(k) for k in json.loads(node.attrs["keys"])]
        return {k: _read(node[str(i)]) for i, k in enumerate(keys)}
    if kind in ("list", "tuple"):
        items = [_read(node[str(i)]) for i in range(len(node))]
        return tuple(items) if kind == "tuple" else items
    value = node[()]
    if kind == "str":
        return value.decode() if isinstance(value, bytes) else str(value)
    if kind in ("bool", "int", "float", "complex"):
        return {"bool": bool, "int": int, "float": float, "complex": complex}[kind](value)
    return value


def save(obj, path, noise_covariance: bool = False):
    """Save a result (or a list/dict of results) to an HDF5 file.

    ``noise_covariance=True`` also stores the noise covariance on each fit's window (needed for
    ``FitResult.mismatch(K="fit")``; can be large for GP noise).
    """
    from . import __version__

    with h5py.File(path, "w") as f:
        f.attrs["bayrnr_version"] = __version__
        f.attrs["format"] = _FORMAT
        _write(f, "result", obj, {"noise_covariance": noise_covariance})


def load(path):
    """Load a result saved with :func:`save`."""
    with h5py.File(path, "r") as f:
        if int(f.attrs.get("format", 0)) > _FORMAT:
            raise ValueError("This file was written by a newer version of BayRNR.")
        return _read(f["result"])
