"""Download and load the public SXS Ext-CCE waveforms (SXS:BBH_ExtCCE:0001 ... 0013).

These are the 13 Cauchy-characteristic-extracted simulations used to train the GP noise models of
arXiv:2510.11783. They are hosted on Zenodo; files are downloaded once and cached (see
:func:`bayrnr._config.cache_dir`). Files are read with the ``sxs`` package.

By default the centre-of-mass-corrected waveforms are returned, with t = 0 at the peak of |h_22|. The paper instead
mapped the waveforms to the BMS superrest frame of the remnant 300 M after the peak; ``superrest=True`` does this too
(it needs the optional ``scri`` package, ``pip install bayrnr[superrest]``, and downloads all Weyl scalars). The
pretrained noise models (:meth:`bayrnr.noise.GPNoise.pretrained`) assume superrest-frame data.
"""

from __future__ import annotations

import json
import urllib.request
import warnings
from importlib import resources

import numpy as np

from ._config import BayRNRWarning, cache_dir
from .waveform import Waveform

__all__ = ["load_ext_cce", "ext_cce_ids", "load_sxs"]

_ZENODO = "https://zenodo.org/records/{record}/files/{name}?download=1"
_FILES = {"strain": "rhOverM", "news": "r2News", "psi4": "rMPsi4"}
_WEYL = {"Psi4": "rMPsi4", "Psi3": "r2Psi3", "Psi2": "r3Psi2OverM", "Psi1": "r4Psi1OverM2", "Psi0": "r5Psi0OverM3"}


def _catalog() -> dict:
    with resources.files("bayrnr").joinpath("data", "ext_cce_catalog.json").open() as f:
        return json.load(f)


def ext_cce_ids() -> list[str]:
    """IDs of the available Ext-CCE simulations."""
    return sorted(_catalog())


def _download(record: str, name: str, sim_id: str):
    path = cache_dir() / f"ExtCCE_{sim_id}" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = _ZENODO.format(record=record, name=name)
        print(f"bayrnr: downloading {name} for SXS:BBH_ExtCCE:{sim_id} ...")
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def _resolve_id(sim_id) -> str:
    sim_id = str(sim_id).split(":")[-1]
    sim_id = f"{int(sim_id):04d}" if sim_id.isdigit() else sim_id
    if sim_id not in _catalog():
        raise KeyError(f"Unknown Ext-CCE simulation {sim_id!r}; available: {ext_cce_ids()}.")
    return sim_id


def _load_sxs(path):
    import sxs

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*metadata.*")
        return sxs.load(str(path))


def load_ext_cce(
    sim_id="0001",
    level: int = 5,
    radius: int | None = None,
    kind: str = "strain",
    dt: float | None = 0.1,
    superrest: bool = False,
    ell_max: int | None = 8,
    peak_mode=(2, 2),
) -> Waveform:
    """Load one SXS Ext-CCE waveform as a :class:`bayrnr.Waveform`.

    Parameters
    ----------
    sim_id : str or int
        Simulation number, e.g. ``"0001"`` or ``1``.
    level : int
        Numerical resolution (3, 4 or 5; 5 is the highest).
    radius : int, optional
        Worldtube radius (e.g. 292 for 0001). Default: the catalog's preferred radius (the second smallest, as in
        the paper).
    kind : {"strain", "news", "psi4"}
    dt : float or None
        Interpolate onto a uniform grid with this spacing (``None`` keeps the native, non-uniform sampling).
    superrest : bool
        Map to the superrest frame 300 M after the peak (needs ``scri``). Experimental: this needs tens of GB of
        memory for a full Ext-CCE run, so it is best done on a cluster.
    ell_max : int or None
        Keep only modes with ``l <= ell_max``.
    peak_mode : tuple
        Times are shifted so the peak of ``|h|`` in this mode (always of the *strain*) is at t = 0.

    Returns
    -------
    Waveform
        With ``Mf``, ``chif`` (remnant mass and spin magnitude from the simulation metadata) and ``kind`` set.
    """
    sim_id = _resolve_id(sim_id)
    entry = _catalog()[sim_id]
    record = entry["record"]
    radius = entry["preferred_radius"] if radius is None else int(radius)
    if kind not in _FILES:
        raise ValueError(f"kind must be one of {sorted(_FILES)} (got {kind!r}).")

    meta_path = _download(record, f"Lev{level}/metadata.json", sim_id)
    metadata = json.loads(meta_path.read_text())
    Mf = float(metadata["remnant_mass"])
    chif = float(np.linalg.norm(metadata["remnant_dimensionless_spin"]))

    if superrest:
        h, data = _superrest(record, sim_id, level, radius, kind)
        Mf, chif = data.pop("Mf"), data.pop("chif")
        wf = data[kind]
    else:

        def load(k):
            name = f"Lev{level}/{_FILES[k]}_BondiCce_R{radius:04d}_CoM"
            _download(record, name + ".json", sim_id)
            return Waveform.from_sxs(_load_sxs(_download(record, name + ".h5", sim_id)), Mf=Mf, chif=chif, kind=k,
                                     ell_max=ell_max)  # fmt: skip

        wf = load(kind)
        h = wf if kind == "strain" else load("strain")

    wf = _regrid_and_shift(wf, h, dt, peak_mode)
    wf.metadata.update(simulation=f"SXS:BBH_ExtCCE:{sim_id}", level=level, radius=radius, superrest=superrest)
    return wf


def _regrid_and_shift(wf, h, dt, peak_mode):
    """Interpolate onto a uniform grid of spacing ``dt`` (if given) and put the peak of ``|h[peak_mode]|`` at t = 0."""
    if dt is not None:
        grid = np.arange(np.ceil(wf.times[0] / dt) * dt, wf.times[-1], dt)
        h = h.interpolate(grid) if h is not wf else None
        wf = wf.interpolate(grid)
        h = wf if h is None else h
    t_peak = h.peak_time(peak_mode)
    wf = wf.shifted(t_peak)
    wf.metadata["peak_time"] = t_peak
    return wf


def load_sxs(
    name: str,
    kind: str = "strain",
    dt: float | None = 0.1,
    ell_max: int | None = 8,
    peak_mode=(2, 2),
    extrapolation: str | None = None,
    **load_kwargs,
) -> Waveform:
    """Load any simulation of the SXS catalog (via ``sxs.load``) as a :class:`bayrnr.Waveform`.

    Parameters
    ----------
    name : str
        SXS location string, e.g. ``"SXS:BBH:0305"`` (optionally with version and Lev, ``"SXS:BBH:0305v2.0/Lev6"``).
    kind : {"strain", "news", "psi4"}
        The news is the time derivative of the strain.
    dt : float or None
        Interpolate onto a uniform grid with this spacing (``None`` keeps the native sampling).
    ell_max : int or None
        Keep only modes with ``l <= ell_max``.
    peak_mode : tuple
        Times are shifted so the peak of the strain in this mode is at t = 0.
    extrapolation : str, optional
        Extrapolation order for older catalog data (``"N2"``, ``"N3"``, ``"N4"``, ``"Outer"``).
    **load_kwargs
        Passed on to ``sxs.load`` (e.g. ``download=False``).

    Returns
    -------
    Waveform
        With ``Mf`` and ``chif`` (remnant mass and spin magnitude) from the simulation metadata.
    """
    import sxs

    if kind not in _FILES:
        raise ValueError(f"kind must be one of {sorted(_FILES)} (got {kind!r}).")
    if extrapolation is not None:
        load_kwargs["extrapolation"] = extrapolation
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*metadata.*")
        sim = sxs.load(name, **load_kwargs)
        meta = sim.metadata
        Mf = float(meta["remnant_mass"])
        chif = float(np.linalg.norm(meta["remnant_dimensionless_spin"]))

        def convert(w, k):
            return Waveform.from_sxs(w, Mf=Mf, chif=chif, kind=k, ell_max=ell_max)

        h = convert(sim.h, "strain")
        wf = {"strain": h, "news": lambda: convert(sim.h.dot, "news"), "psi4": lambda: convert(sim.psi4, "psi4")}[kind]
        wf = wf if kind == "strain" else wf()
    wf = _regrid_and_shift(wf, h, dt, peak_mode)
    wf.metadata.update(simulation=name, remnant_mass=Mf, remnant_spin=chif)
    return wf


def _superrest(record, sim_id, level, radius, kind):
    try:
        import scri
    except ImportError:  # pragma: no cover - optional dependency
        raise ImportError("superrest=True needs the scri package: pip install 'bayrnr[superrest]'") from None
    warnings.warn(
        "Mapping to the superrest frame is slow and memory-hungry (tens of GB for a full Lev5 Ext-CCE run); "
        "it is best done on a cluster.",
        BayRNRWarning,
        stacklevel=3,
    )
    paths = {}
    for key, stem in {"h": "rhOverM", **_WEYL}.items():
        name = f"Lev{level}:{stem}_BondiCce_R{radius:04d}"
        _download(record, name + ".json", sim_id)
        paths[key] = str(_download(record, name + ".h5", sim_id))
    abd = scri.SpEC.create_abd_from_h5(file_format="RPDMB", **paths)
    h = abd.h
    t_peak = h.t[np.argmax(np.abs(h.data[:, h.index(2, 2)]))]
    abd_prime, *_ = abd.map_to_superrest_frame(t_0=t_peak + 300)
    Mf = float(abd_prime.bondi_rest_mass()[-1])
    chif = float(np.linalg.norm(abd_prime.bondi_dimensionless_spin()[-1]))

    def to_wf(w, k):
        return Waveform(np.asarray(w.t), {(l, m): w.data[:, w.index(l, m)] for l, m in w.LM}, Mf=Mf, chif=chif, kind=k)

    hp = to_wf(abd_prime.h, "strain")
    out = {"strain": hp, "Mf": Mf, "chif": chif}
    if kind == "news":
        out["news"] = to_wf(abd_prime.h.dot, "news")
    elif kind == "psi4":
        out["psi4"] = to_wf(abd_prime.psi4, "psi4")
    return hp, out
