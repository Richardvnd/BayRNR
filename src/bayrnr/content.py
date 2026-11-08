"""The QNM content of a ringdown as a function of start time: :class:`ModeContent`.

:func:`bayrnr.select` returns a :class:`ModeContent` when given an array of start times. It behaves as the list of
:class:`~bayrnr.fits.select.SelectResult` (one per start time) and adds summaries across start times: which modes are
present when (:meth:`ModeContent.presence`, :meth:`ModeContent.table`), the amplitude of a mode at every start time
(:meth:`ModeContent.amplitudes`), and the figure of arXiv:2510.13954 (:meth:`ModeContent.plot`).
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from ._config import DEFAULT_QUANTILES
from .modes import parse_mode

__all__ = ["ModeContent"]

#: Colours of the l = 2, ..., 6 groups (interpolated), and of nonlinear QNMs and constants.
PALETTE = ["#395470", "#5A7A87", "#A4C9A7", "#D3C76A", "#E9DF83"]
SPECIAL_COLOUR = "#C26C88"
L_GROUPS = [2, 3, 4, 5, 6]
MIRROR_HATCH = "///////////"


def _row_key(mode):
    """(group (l, m), sort key within group, shown as a row) of a mode, as in the paper's figure."""
    if mode.kind == "qnm":
        l, m, n, p = mode.components[0]
        return (l, m), n, p == 1
    if mode.kind == "nonlinear":
        return mode.ell_m, 100, True
    if mode.kind == "gdw":
        return mode.ell_m, 300, True  # own key: string labels do not sort against custom-frequency floats
    return mode.ell_m, 200, True  # constants and custom frequencies


def nonlinear_label(mode) -> str:
    """Mathtext label of a nonlinear QNM, e.g. ``$(2,2,0,+)^2$`` or ``$(2,2,0,+) \\times (3,3,0,+)$``."""
    counts = Counter(mode.components)
    parts = []
    for (l, m, n, p), k in counts.items():
        s = f"({l},{m},{n},{'+' if p > 0 else '-'})"
        parts.append(s + (f"^{k}" if k > 1 else ""))
    return "$" + r" \times ".join(parts) + "$"


def _runs(mask):
    """(start, stop) index pairs of the runs of True in a boolean array."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(int)))
    return list(zip(edges[::2], edges[1::2]))


class ModeContent(list):
    """Mode-selection results over a sequence of start times (a list of ``SelectResult``)."""

    @property
    def t0(self) -> np.ndarray:
        return np.array([r.t0 for r in self])

    @property
    def modes(self) -> list:
        """Every mode selected at any start time, in order of first appearance."""
        seen = {}
        for r in self:
            for m in r.modes:
                seen.setdefault(tuple(m), None)
        return list(seen)

    def presence(self, modes=None) -> np.ndarray:
        """Boolean array (n_modes, n_t0): whether each mode (default: :attr:`modes`) is selected at each t0."""
        modes = self.modes if modes is None else [parse_mode(m).label for m in modes]
        chosen = [{tuple(m) for m in r.modes} for r in self]
        return np.array([[m in c for c in chosen] for m in modes], dtype=bool).reshape(len(modes), len(self))

    @property
    def p_values(self) -> np.ndarray:
        """Posterior-predictive p-value of the final fit at each t0 (NaN where unavailable)."""
        return np.array([np.nan if r.fit is None or r.fit.p_value is None else r.fit.p_value for r in self])

    def table(self) -> str:
        """A text summary: for each mode, the start-time ranges where it is selected."""
        t0 = self.t0
        lines = [f"Mode content over t0 = {t0[0]:g} ... {t0[-1]:g} ({len(t0)} start times)"]
        width = max([len(str(parse_mode(m))) for m in self.modes] + [4])
        for m, row in zip(self.modes, self.presence()):
            spans = ", ".join(f"{t0[a]:g}" if b - a == 1 else f"{t0[a]:g}-{t0[b - 1]:g}" for a, b in _runs(row))
            lines.append(f"{str(parse_mode(m)):>{width}}  {spans}")
        p = self.p_values
        if np.any(np.isfinite(p)):
            lines.append(f"{'p':>{width}}  " + " ".join(f"{x:.2f}" for x in p))
        return "\n".join(lines)

    def __repr__(self):
        return f"<ModeContent: {len(self)} start times, {len(self.modes)} modes>"

    # ------------------------------------------------------------------------------------------------------------------

    def amplitudes(self, mode, t_ref: float | None = None, quantiles=DEFAULT_QUANTILES, prior: int = 1,
                   target=None) -> np.ndarray:  # fmt: skip
        """Quantiles of ``|C|`` of ``mode`` at every start time, shape (n_quantiles, n_t0); NaN where absent.

        ``t_ref`` refers the amplitudes to a common time (a time on the data's clock, or ``"peak"`` for each fit's
        ``t_peak``) instead of each fit's ``t0``, so that values at different start times can be compared.
        """
        q = np.atleast_1d(quantiles)
        out = np.full((len(q), len(self)), np.nan)
        label = parse_mode(mode).label
        for i, r in enumerate(self):
            if r.fit is None or label not in [tuple(m) for m in r.fit.modes]:
                continue
            p = r.fit._index(label, target)
            C = r.fit.amplitudes_at(t_ref) if t_ref is not None else r.fit.amplitude_samples
            table = r.fit.quantiles(q, prior=prior, amplitudes=C)
            out[:, i] = [table[float(x)][p] for x in q]
        return out

    # ------------------------------------------------------------------------------------------------------------------

    def _layout(self, groups):
        rows = {}
        for label in self.modes:
            mode = parse_mode(label)
            group, key, shown = _row_key(mode)
            if shown and (groups is None or group in groups):
                rows.setdefault(group, []).append((key, mode))
        ordered = sorted(rows.items(), key=lambda g: (g[0][0], -g[0][1]))
        y, positions, group_rows = 0.0, {}, []
        for group, members in ordered:
            members.sort(key=lambda km: (km[0], km[1].label))
            for i, (_, mode) in enumerate(members):
                if mode.kind != "qnm" and i > 0:
                    y += 0.25  # room for the label above the bar
                positions[mode.label] = y
                y += 0.3
            group_rows.append((group, [m for _, m in members]))
            y += 0.6
        return positions, group_rows, y

    def plot(self, ax=None, groups=None, p_threshold: float = 0.9, colours=PALETTE, bar_height: float = 0.2,
             overtone_labels: bool = True):  # fmt: skip
        """The mode-content figure of arXiv:2510.13954.

        One row per selected mode, grouped by (l, m), with a bar wherever the mode is selected. Overtones sit below
        their fundamental and fade with n; hatching marks start times at which the mirror mode (l, m, n, -1) is also
        selected; nonlinear QNMs and constants are drawn in pink in the group of their (l, m). The grey band covers
        start times up to the last one whose final-fit p-value exceeds ``p_threshold``.

        Parameters
        ----------
        groups : list of (l, m), optional
            Which groups to show (default: all with a selected prograde mode).
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap

        t0 = self.t0
        dt = float(np.median(np.diff(t0))) if len(t0) > 1 else 1.0
        widths = np.append(np.diff(t0), dt)
        groups = None if groups is None else {tuple(g) for g in groups}
        positions, group_rows, y_end = self._layout(groups)
        cmap = LinearSegmentedColormap.from_list("bayrnr", list(colours))
        l_colour = {l: cmap(i / (len(L_GROUPS) - 1)) for i, l in enumerate(L_GROUPS)}
        chosen = [{tuple(m) for m in r.modes} for r in self]

        if ax is None:
            n_rows = len(positions)
            _, ax = plt.subplots(figsize=(7.06, 1.0 + 0.11 * n_rows + 0.2 * len(group_rows)))

        ticks, tick_labels = [], []
        for (l, m), members in group_rows:
            for mode in members:
                y = positions[mode.label]
                present = np.array([mode.label in c for c in chosen])
                if mode.kind == "qnm":
                    n = mode.components[0][2]
                    colour, alpha = l_colour.get(l, l_colour[L_GROUPS[-1]]), max(1.0 - 0.12 * n, 0.1)
                    mirror = np.array([(l, m, n, -1) in c for c in chosen])
                    label = f"({l},{m},{n})" if mode is members[0] else ""
                else:
                    colour, alpha, mirror = SPECIAL_COLOUR, 1.0, np.zeros(len(t0), bool)
                    label = ""
                for hatched in (False, True):
                    segments = [(t0[a] - widths[a] / 2, t0[b - 1] + widths[b - 1] / 2 - (t0[a] - widths[a] / 2))
                                for a, b in _runs(present & (mirror == hatched))]  # fmt: skip
                    if segments:
                        ax.broken_barh(segments, (y - bar_height / 2, bar_height), facecolors=colour, alpha=alpha,
                                       edgecolor="none", hatch=MIRROR_HATCH if hatched else None)  # fmt: skip
                if mode.kind != "qnm" and present.any():
                    a, b = max(_runs(present), key=lambda r: r[1] - r[0])
                    text = nonlinear_label(mode) if mode.kind == "nonlinear" else str(mode)
                    ax.text((t0[a] + t0[b - 1]) / 2, y - bar_height * 0.6, text, fontsize=6, va="bottom", ha="center")
                ticks.append(y)
                tick_labels.append(label)
            if overtone_labels and (l, m) == group_rows[0][0]:
                for mode in members[1:]:
                    if mode.kind == "qnm":
                        ax.annotate(f"$n={mode.components[0][2]}$", (0, positions[mode.label]), xytext=(-4, 0),
                                    xycoords=("axes fraction", "data"), textcoords="offset points", fontsize=4.5,
                                    va="center", ha="right")  # fmt: skip

        p = self.p_values
        above = np.flatnonzero(p > p_threshold)
        if above.size:
            i = above[-1] + 1
            edge = t0[i] - dt / 2 if i < len(t0) else t0[-1] + dt / 2
            ax.axvspan(t0[0] - dt / 2, edge, color="grey", alpha=0.2, zorder=0, lw=0)

        ax.set_yticks(ticks)
        ax.set_yticklabels(tick_labels)
        ax.tick_params(axis="y", direction="out", right=False)
        ax.set_xlim(t0[0] - widths[0] / 2, t0[-1] + widths[-1] / 2)
        ax.set_ylim(-0.5, y_end - 0.6)
        ax.invert_yaxis()
        ax.set_xlabel(r"Start time $t_0\ [M]$")
        ax.set_ylabel(r"Ringdown mode $(\ell, m, n)$")
        return ax

    def plot_amplitudes(self, modes=None, t_ref="peak", ax=None, quantiles=(0.05, 0.5, 0.95),
                        prior: int = 1, log: bool = True):  # fmt: skip
        """Amplitude of each mode against start time: median line and shaded band between the outer quantiles.

        Amplitudes are referred to ``t_ref`` (default ``"peak"``, the strain peak ``t_peak`` of each fit), so a
        stable mode gives a flat line.
        """
        import matplotlib.pyplot as plt

        modes = self.modes if modes is None else modes
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.5))
        t0 = self.t0
        for mode in modes:
            lo, mid, hi = self.amplitudes(mode, t_ref, quantiles, prior)
            parsed = parse_mode(mode)
            label = nonlinear_label(parsed) if parsed.kind == "nonlinear" else str(parsed)
            line = ax.plot(t0, mid, label=label)[0]
            ax.fill_between(t0, lo, hi, color=line.get_color(), alpha=0.25, lw=0)
        if log:
            ax.set_yscale("log")
        ax.set_xlabel(r"Start time $t_0\ [M]$")
        where = "" if t_ref is None else " at the peak" if t_ref == "peak" else f" at $t = {t_ref:g}$"
        ax.set_ylabel(r"$|C|$" + where)
        ax.legend(fontsize=7, ncol=2)
        return ax
