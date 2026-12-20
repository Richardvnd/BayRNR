"""Parsing and validation of mode labels.

BayRNR understands five kinds of "mode" (i.e. a single complex-amplitude term in the ringdown model):

==================  ================================  =============================================================
Kind                Label                             Meaning
==================  ================================  =============================================================
linear QNM          ``(l, m, n, p)``                  Kerr QNM; ``p=+1`` regular, ``p=-1`` mirror mode
quadratic QNM       ``(l1, m1, n1, p1, l2, m2, n2, p2)``  frequency ``w1 + w2`` (second-order perturbation theory)
cubic QNM           12 integers (three linear labels)  frequency ``w1 + w2 + w3``
constant            ``(l, m)``                        a constant offset in the ``(l, m)`` spherical mode
custom frequency    ``(l, m, Re(w), Im(w))``          a damped sinusoid with a user-chosen fixed frequency,
                                                      appearing only in the ``(l, m)`` spherical mode
Gaussian direct     ``(l, m, "GDWnews")`` or          the Gaussian direct wave (GDW) with constants calibrated on the
wave                ``(l, m, "GDWstrain")``           news or the strain (see :func:`bayrnr.core.gdw_frequency`),
                                                      appearing only in the ``(l, m)`` spherical mode
==================  ================================  =============================================================

Custom frequencies are distinguished from linear QNMs by type: the last two entries must be floats
(e.g. ``(2, 2, 0.5, -0.08)``), while QNM labels contain only integers. Custom frequencies are given in the same
units as the waveform times (usually the total binary mass ``M``) and are *not* rescaled with the remnant mass.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

__all__ = ["Mode", "parse_mode", "parse_modes", "parse_spherical_mode"]


def _is_int(x) -> bool:
    return isinstance(x, Integral) and not isinstance(x, bool)


def _sign_str(p: int) -> str:
    return "+" if p > 0 else "-"


@dataclass(frozen=True)
class Mode:
    """A parsed mode label. Create these with :func:`parse_mode` rather than directly."""

    label: tuple
    kind: str  # "qnm", "nonlinear", "constant", "custom" or "gdw"
    components: tuple = ()  # the linear QNMs (l, m, n, p) making up a (non)linear QNM
    custom_omega: complex | None = None

    @property
    def order(self) -> int:
        """Perturbation-theory order: 1 for linear QNMs, 2 for quadratic, 3 for cubic, 0 otherwise."""
        return len(self.components)

    @property
    def ell_m(self) -> tuple[int, int]:
        """The ``(l, m)`` the mode naturally belongs to (summed over components for nonlinear QNMs)."""
        if self.kind in ("constant", "custom", "gdw"):
            return self.label[0], self.label[1]
        return sum(c[0] for c in self.components), sum(c[1] for c in self.components)

    @property
    def is_qnm(self) -> bool:
        return self.kind in ("qnm", "nonlinear")

    def __str__(self) -> str:
        if self.kind == "constant":
            return f"const({self.label[0]},{self.label[1]})"
        if self.kind == "gdw":
            return f"{self.label[2]}({self.label[0]},{self.label[1]})"
        if self.kind == "custom":
            w = self.custom_omega
            return f"custom({self.label[0]},{self.label[1]};{w.real:g}{w.imag:+g}i)"
        return "x".join(f"({l},{m},{n},{_sign_str(p)})" for l, m, n, p in self.components)

    def __repr__(self) -> str:
        return f"Mode{self.label}"


def _check_linear(l, m, n, p, original) -> tuple[int, int, int, int]:
    if not all(_is_int(x) for x in (l, m, n, p)):
        raise ValueError(f"QNM label {original!r} must contain integers only.")
    l, m, n, p = int(l), int(m), int(n), int(p)
    if l < 2:
        raise ValueError(f"QNM label {original!r}: l must be >= 2.")
    if abs(m) > l:
        raise ValueError(f"QNM label {original!r}: |m| must be <= l.")
    if n < 0:
        raise ValueError(f"QNM label {original!r}: overtone index n must be >= 0.")
    if p not in (1, -1):
        raise ValueError(f"QNM label {original!r}: the last entry (p) must be +1 (regular) or -1 (mirror).")
    return l, m, n, p


def parse_mode(mode) -> Mode:
    """Convert a user-supplied mode label into a :class:`Mode`.

    Parameters
    ----------
    mode : tuple or Mode
        See the module docstring for the accepted formats.

    Returns
    -------
    Mode
    """
    if isinstance(mode, Mode):
        return mode
    try:
        mode = tuple(mode)
    except TypeError:
        raise ValueError(f"Cannot interpret {mode!r} as a mode label; expected a tuple such as (2, 2, 0, 1).") from None

    if len(mode) == 2:
        if not all(_is_int(x) for x in mode):
            raise ValueError(f"Constant-term label {mode!r} must be two integers (l, m).")
        l, m = int(mode[0]), int(mode[1])
        if l < 2 or abs(m) > l:
            raise ValueError(f"Constant-term label {mode!r} is not a valid spherical-harmonic index.")
        return Mode(label=(l, m), kind="constant")

    if len(mode) == 4 and (isinstance(mode[2], float) or isinstance(mode[3], float)):
        l, m, re_w, im_w = mode
        if not (_is_int(l) and _is_int(m)) or not (isinstance(re_w, Real) and isinstance(im_w, Real)):
            raise ValueError(f"Custom-frequency label {mode!r} must be (l, m, Re(omega), Im(omega)).")
        l, m = int(l), int(m)
        if l < 2 or abs(m) > l:
            raise ValueError(f"Custom-frequency label {mode!r} has an invalid spherical-harmonic index.")
        return Mode(label=(l, m, float(re_w), float(im_w)), kind="custom", custom_omega=complex(re_w, im_w))

    if len(mode) in (4, 8, 12):
        components = tuple(_check_linear(*mode[i : i + 4], original=mode) for i in range(0, len(mode), 4))
        label = tuple(x for c in components for x in c)
        return Mode(label=label, kind="qnm" if len(components) == 1 else "nonlinear", components=components)

    if len(mode) == 3 and isinstance(mode[2], str):
        l, m, name = mode
        if name not in ("GDWnews", "GDWstrain") or not (_is_int(l) and _is_int(m)) or l < 2 or abs(m) > l:
            raise ValueError(f"Mode label {mode!r}: the only string labels are the Gaussian direct waves "
                             "(l, m, \"GDWnews\") and (l, m, \"GDWstrain\").")
        return Mode(label=(int(l), int(m), name), kind="gdw")

    raise ValueError(
        f"Cannot interpret {mode!r} as a mode label. Expected (l, m, n, p) for a QNM, 8 or 12 integers for a "
        "quadratic or cubic QNM, (l, m) for a constant, (l, m, Re(omega), Im(omega)) for a custom frequency, or "
        "(l, m, \"GDWnews\") or (l, m, \"GDWstrain\") for the Gaussian direct wave."
    )


def parse_modes(modes) -> list[Mode]:
    """Parse a list of mode labels, checking for duplicates."""
    if modes is None:
        return []
    if isinstance(modes, Mode):
        modes = [modes]
    elif isinstance(modes, tuple) and len(modes) > 0 and not isinstance(modes[0], (tuple, list, Mode)):
        # A single label was passed rather than a list of labels.
        modes = [modes]
    parsed = [parse_mode(m) for m in modes]
    seen = set()
    for m in parsed:
        if m.label in seen:
            raise ValueError(f"Mode {m} appears more than once in the mode list.")
        seen.add(m.label)
    return parsed


def parse_spherical_mode(lm) -> tuple[int, int]:
    """Validate a spherical-harmonic index ``(l, m)``."""
    try:
        l, m = lm
    except (TypeError, ValueError):
        raise ValueError(f"Spherical mode {lm!r} must be a pair (l, m).") from None
    if not (_is_int(l) and _is_int(m)) or l < 2 or abs(m) > l:
        raise ValueError(f"Spherical mode {lm!r} is not a valid (l, m) with l >= 2 and |m| <= l.")
    return int(l), int(m)
