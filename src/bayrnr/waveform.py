"""A light-weight container for spherical-harmonic waveform modes, plus converters from common formats.

Every BayRNR function accepts data in any of these forms (see :func:`as_waveform`):

* a :class:`Waveform`;
* an ``sxs`` ``WaveformModes`` object (e.g. from ``sxs.load`` or :func:`bayrnr.load_ext_cce`);
* a dict ``{(l, m): complex array}`` together with ``times=...``;
* a 2D complex array of shape ``(n_modes, n_times)`` together with ``times=...`` and ``modes=[(l, m), ...]``;
* any object with ``times`` and ``h`` attributes (e.g. ``qnmfits`` / old ``bgp_qnm_fits`` simulation objects);
* a ``qnmfits`` best-fit dictionary (its masked ``data``; see :meth:`Waveform.from_qnmfits`);
* a dict ``{(l, m): (times, values)}`` of modes sampled on different grids (see :meth:`Waveform.from_modes`).

Plain time series are turned into waveform modes with :meth:`Waveform.from_timeseries` (one spherical mode) or
:meth:`Waveform.from_modes` (several, possibly on different grids), and further modes added with
:meth:`Waveform.with_mode`. :meth:`Waveform.to_sxs` and :meth:`Waveform.to_qnmfits` convert back.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .modes import parse_spherical_mode

__all__ = ["Waveform", "as_waveform"]

_KIND_ALIASES = {
    "h": "strain",
    "strain": "strain",
    "rhoverm": "strain",
    "news": "news",
    "n": "news",
    "psi4": "psi4",
    "rmpsi4": "psi4",
}


#: sxs ``data_type`` of each waveform kind (the news is the time derivative of the strain).
_SXS_TYPES = {"strain": "h", "news": "hdot", "psi4": "psi4"}


def _spline(times, values, new_times, check=True):
    from scipy.interpolate import make_interp_spline

    if check and (new_times[0] < times[0] - 1e-9 or new_times[-1] > times[-1] + 1e-9):
        raise ValueError(
            f"Cannot interpolate data sampled on [{times[0]:.6g}, {times[-1]:.6g}] onto [{new_times[0]:.6g}, "
            f"{new_times[-1]:.6g}] without extrapolating."
        )
    return make_interp_spline(times, values.real)(new_times) + 1j * make_interp_spline(times, values.imag)(new_times)


def _normalise_kind(kind):
    if kind is None:
        return None
    key = str(kind).lower()
    if key not in _KIND_ALIASES:
        raise ValueError(f"Unknown waveform kind {kind!r}; expected 'strain', 'news' or 'psi4'.")
    return _KIND_ALIASES[key]


@dataclass
class Waveform:
    """Spherical-harmonic modes of a gravitational waveform sampled on a common time grid.

    Parameters
    ----------
    times : array_like, shape (N,)
        Sample times (strictly increasing), usually in units of the total binary mass with t = 0 at the peak.
    modes : dict
        ``{(l, m): complex array of shape (N,)}``.
    Mf, chif : float, optional
        Remnant mass and dimensionless spin magnitude (used as defaults by the fitting functions).
    kind : {"strain", "news", "psi4"}, optional
        Which quantity the modes describe (needed to convert amplitudes to the strain domain).
    metadata : dict, optional
        Anything else worth carrying around.
    """

    times: np.ndarray
    modes: dict
    Mf: float | None = None
    chif: float | None = None
    kind: str | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.times = np.asarray(self.times, dtype=float)
        if self.times.ndim != 1:
            raise ValueError("Waveform times must be a 1D array.")
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("Waveform times must be strictly increasing.")
        modes = {}
        for lm, values in self.modes.items():
            lm = parse_spherical_mode(lm)
            values = np.asarray(values, dtype=complex)
            if values.shape != self.times.shape:
                raise ValueError(f"Mode {lm} has shape {values.shape}, but times has shape {self.times.shape}.")
            modes[lm] = values
        self.modes = modes
        self.kind = _normalise_kind(self.kind)
        if self.chif is not None:
            chif = np.asarray(self.chif, dtype=float)
            self.chif = float(np.linalg.norm(chif)) if chif.ndim else float(chif)
        if self.Mf is not None:
            self.Mf = float(self.Mf)

    # ------------------------------------------------------------------------------------------------------------------

    @property
    def spherical_modes(self) -> list[tuple[int, int]]:
        return list(self.modes.keys())

    def __getitem__(self, lm) -> np.ndarray:
        return self.modes[parse_spherical_mode(lm)]

    def __contains__(self, lm) -> bool:
        return tuple(lm) in self.modes

    def __repr__(self) -> str:
        return (
            f"Waveform(kind={self.kind}, {len(self.modes)} modes, t=[{self.times[0]:.4g}, {self.times[-1]:.4g}], "
            f"N={len(self.times)}, Mf={self.Mf}, chif={self.chif})"
        )

    def data_array(self, spherical_modes) -> np.ndarray:
        """Stack the requested modes into an array of shape ``(n_modes, N)``."""
        missing = [lm for lm in spherical_modes if lm not in self.modes]
        if missing:
            raise KeyError(f"Spherical modes {missing} are not present in the waveform (have {self.spherical_modes}).")
        return np.array([self.modes[lm] for lm in spherical_modes])

    def window(self, t0: float, T: float, t0_method: str = "closest") -> slice:
        """Index range of the analysis window starting at ``t0`` with duration ``T``.

        ``"closest"`` starts at the sample nearest to ``t0`` and stops before the sample nearest to ``t0 + T``;
        ``"geq"`` keeps the samples with ``t0 <= t < t0 + T``.
        """
        t = self.times
        if t0_method == "closest":
            start = int(np.argmin(np.abs(t - t0)))
            stop = int(np.argmin(np.abs(t - t0 - T)))
        elif t0_method == "geq":
            inside = np.flatnonzero((t >= t0 - 1e-9) & (t < t0 + T - 1e-9))
            if len(inside) == 0:
                raise ValueError(f"No samples in the window [{t0}, {t0 + T}).")
            start, stop = int(inside[0]), int(inside[-1]) + 1
        else:
            raise ValueError(f"t0_method must be 'closest' or 'geq' (got {t0_method!r}).")
        if stop - start < 2:
            raise ValueError(
                f"The analysis window t0={t0}, T={T} contains fewer than two samples "
                f"(data span [{t[0]:.4g}, {t[-1]:.4g}])."
            )
        return slice(start, stop)

    def interpolate(self, new_times) -> Waveform:
        """Cubic-spline interpolation of every mode onto ``new_times``."""
        new_times = np.asarray(new_times, dtype=float)
        new = {lm: _spline(self.times, v, new_times, check=False) for lm, v in self.modes.items()}
        return Waveform(new_times, new, Mf=self.Mf, chif=self.chif, kind=self.kind, metadata=dict(self.metadata))

    def shifted(self, dt: float) -> Waveform:
        """Return a copy with ``dt`` subtracted from the times."""
        return Waveform(self.times - dt, dict(self.modes), self.Mf, self.chif, self.kind, dict(self.metadata))

    def peak_time(self, mode=(2, 2)) -> float:
        """Time of the maximum amplitude of ``mode`` (on the sample grid)."""
        return float(self.times[np.argmax(np.abs(self[mode]))])

    def select(self, spherical_modes) -> Waveform:
        """Return a copy containing only ``spherical_modes``."""
        return Waveform(
            self.times,
            {lm: self[lm] for lm in spherical_modes},
            self.Mf,
            self.chif,
            self.kind,
            dict(self.metadata),
        )

    def with_mode(self, lm, values, times=None) -> Waveform:
        """Return a copy with spherical mode ``lm`` added (or replaced).

        ``values`` is a complex array on this waveform's time grid, or on ``times`` (it is then interpolated onto
        this waveform's grid, which must lie within ``times``).
        """
        values = np.asarray(values, dtype=complex)
        if times is not None:
            times = np.asarray(times, dtype=float)
            if not (times.shape == self.times.shape and np.array_equal(times, self.times)):
                values = _spline(times, values, self.times)
        modes = dict(self.modes)
        modes[parse_spherical_mode(lm)] = values
        return Waveform(self.times, modes, self.Mf, self.chif, self.kind, dict(self.metadata))

    def to_qnmfits(self) -> tuple[np.ndarray, dict]:
        """``(times, {(l, m): array})``, the data format of the ``qnmfits`` fitting functions."""
        return self.times, dict(self.modes)

    def to_sxs(self, ell_min: int | None = None, ell_max: int | None = None):
        """Convert to an ``sxs`` ``WaveformModes`` object (modes not present are set to zero)."""
        import sxs

        ells = [l for l, _ in self.modes]
        ell_min = min(ells) if ell_min is None else int(ell_min)
        ell_max = max(ells) if ell_max is None else int(ell_max)
        LM = [(l, m) for l in range(ell_min, ell_max + 1) for m in range(-l, l + 1)]
        data = np.zeros((len(self.times), len(LM)), dtype=complex)
        for i, lm in enumerate(LM):
            if lm in self.modes:
                data[:, i] = self.modes[lm]
        kwargs = {"data_type": _SXS_TYPES[self.kind]} if self.kind else {}
        return sxs.WaveformModes(data, time=self.times, time_axis=0, modes_axis=1, ell_min=ell_min, ell_max=ell_max,
                                 spin_weight=-2, **kwargs)  # fmt: skip

    @classmethod
    def from_timeseries(cls, times, values, mode=(2, 2), *, cross=None, Mf=None, chif=None, kind=None,
                        metadata=None) -> Waveform:  # fmt: skip
        """A waveform with one spherical mode from a plain time series.

        Parameters
        ----------
        times : array_like
            Sample times.
        values : array_like
            The complex mode ``h = h_+ - i h_x``; or, with ``cross=``, the real plus polarisation.
        mode : (l, m)
            Which spherical mode the series is.
        cross : array_like, optional
            The cross polarisation, combined as ``values - 1j * cross``.

        Add further modes with :meth:`with_mode`, or build several at once with :meth:`from_modes`.
        """
        values = np.asarray(values)
        if cross is not None:
            if np.iscomplexobj(values):
                raise ValueError("With cross=..., values must be the real plus polarisation.")
            values = values - 1j * np.asarray(cross)
        return cls(times, {mode: values}, Mf=Mf, chif=chif, kind=kind, metadata=dict(metadata or {}))

    @classmethod
    def from_modes(cls, series: dict, times=None, dt: float | None = None, *, Mf=None, chif=None, kind=None,
                   metadata=None) -> Waveform:  # fmt: skip
        """A waveform from several time series, one per spherical mode, possibly sampled on different grids.

        Parameters
        ----------
        series : dict
            ``{(l, m): (times, values)}``.
        times : array_like, optional
            Common time grid. Default: the shared grid if all series have the same times, otherwise a uniform grid
            with spacing ``dt`` (default: the finest median spacing of the series) over the interval covered by
            every series. Series are interpolated onto it with cubic splines.
        """
        items = {parse_spherical_mode(lm): (np.asarray(t, float), np.asarray(v, complex)) for lm, (t, v) in
                 series.items()}  # fmt: skip
        if not items:
            raise ValueError("Give at least one mode.")
        grids = [t for t, _ in items.values()]
        if times is None:
            first = grids[0]
            if dt is None and all(g.shape == first.shape and np.array_equal(g, first) for g in grids):
                times = first
            else:
                dt = min(float(np.median(np.diff(g))) for g in grids) if dt is None else float(dt)
                lo, hi = max(g[0] for g in grids), min(g[-1] for g in grids)
                if hi <= lo:
                    raise ValueError("The time series do not overlap.")
                times = lo + dt * np.arange(int(np.floor((hi - lo) / dt * (1 + 1e-12))) + 1)
        times = np.asarray(times, float)
        modes = {lm: v if t.shape == times.shape and np.array_equal(t, times) else _spline(t, v, times)
                 for lm, (t, v) in items.items()}  # fmt: skip
        return cls(times, modes, Mf=Mf, chif=chif, kind=kind, metadata=dict(metadata or {}))

    @classmethod
    def from_qnmfits(cls, obj, times=None, *, which: str = "data", mode=(2, 2), Mf=None, chif=None,
                     kind=None) -> Waveform:  # fmt: skip
        """Convert ``qnmfits`` data into a :class:`Waveform`.

        ``obj`` may be a dict of modes ``{(l, m): array}`` (with ``times``), a simulation object with ``times``
        and ``h`` attributes, or the best-fit dict returned by a ``qnmfits`` (or :mod:`bayrnr.ls`) fit, in which
        case ``which="data"`` or ``"model"`` picks the (masked) data or the best-fit model; a single-mode fit is
        assigned to spherical mode ``mode``.
        """
        if isinstance(obj, dict) and "model_times" in obj:
            if which not in ("data", "model"):
                raise ValueError("which must be 'data' or 'model'.")
            values = obj[which]
            modes = dict(values) if isinstance(values, dict) else {mode: values}
            wf = cls(obj["model_times"], modes)
        elif hasattr(obj, "times") and hasattr(obj, "h"):
            wf = cls(np.asarray(obj.times), dict(obj.h), Mf=getattr(obj, "Mf", None),
                     chif=getattr(obj, "chif_mag", getattr(obj, "chif", None)))  # fmt: skip
        elif isinstance(obj, dict):
            if times is None:
                raise ValueError("Pass the sample times with times=... for a dict of modes.")
            wf = cls(times, obj)
        else:
            raise TypeError(f"Cannot convert {type(obj).__name__} from qnmfits format.")
        return Waveform(wf.times, wf.modes, Mf=Mf if Mf is not None else wf.Mf,
                        chif=chif if chif is not None else wf.chif, kind=kind)  # fmt: skip

    @classmethod
    def from_sxs(cls, wm, Mf=None, chif=None, kind=None, ell_max=None) -> Waveform:
        """Build a :class:`Waveform` from an ``sxs`` ``WaveformModes`` object."""
        times = np.asarray(wm.t)
        data = np.asarray(wm.data)
        LM = np.asarray(wm.LM)
        modes = {(int(l), int(m)): data[:, i] for i, (l, m) in enumerate(LM) if ell_max is None or l <= ell_max}
        if kind is None:
            kind = _sxs_kind(wm)
        if Mf is None or chif is None:
            meta = getattr(wm, "metadata", None) or {}
            Mf = Mf if Mf is not None else meta.get("remnant_mass")
            chif = chif if chif is not None else meta.get("remnant_dimensionless_spin")
        return cls(times, modes, Mf=Mf, chif=chif, kind=kind)


def _sxs_kind(wm):
    data_type = str(getattr(wm, "data_type", "")).lower()
    if data_type in ("h", "rhoverm", "strain"):
        return "strain"
    if "news" in data_type or data_type == "hdot":
        return "news"
    if "psi4" in data_type:
        return "psi4"
    return None


def as_waveform(data, times=None, modes=None, Mf=None, chif=None, kind=None) -> Waveform:
    """Convert any supported data format into a :class:`Waveform` (see the module docstring).

    ``Mf``, ``chif`` and ``kind`` override any values carried by ``data``.
    """
    if isinstance(data, Waveform):
        wf = data
        if times is not None:
            raise ValueError("times cannot be given together with a Waveform.")
    elif hasattr(data, "LM") and hasattr(data, "t") and hasattr(data, "data"):
        wf = Waveform.from_sxs(data)
    elif (hasattr(data, "times") and hasattr(data, "h")) or (isinstance(data, dict) and "model_times" in data):
        wf = Waveform.from_qnmfits(data)
    elif isinstance(data, dict) and data and all(isinstance(v, tuple) and len(v) == 2 for v in data.values()):
        wf = Waveform.from_modes(data, times=times)
    elif isinstance(data, dict):
        if times is None:
            raise ValueError("When data is a dict of modes, the sample times must be given with times=...")
        wf = Waveform(times, data)
    else:
        arr = np.asarray(data)
        if times is None or modes is None:
            raise ValueError(
                "When data is an array, give times=... and modes=[(l, m), ...] describing its rows; "
                "alternatively pass a dict {(l, m): array}, an sxs WaveformModes object or a bayrnr.Waveform."
            )
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[0] != len(modes):
            raise ValueError(f"data has {arr.shape[0]} rows but {len(modes)} modes were given.")
        wf = Waveform(times, dict(zip(modes, arr)))

    if Mf is not None or chif is not None or kind is not None:
        wf = Waveform(
            wf.times,
            wf.modes,
            Mf=Mf if Mf is not None else wf.Mf,
            chif=chif if chif is not None else wf.chif,
            kind=kind if kind is not None else wf.kind,
            metadata=dict(wf.metadata),
        )
    return wf
