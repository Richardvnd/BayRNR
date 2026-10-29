import numpy as np
import pytest
import qnm

from bayrnr import kerr, mixing
from bayrnr.modes import parse_mode, parse_modes


def test_frequency_matches_qnm_package():
    for ell, m, n in [(2, 2, 0), (2, 2, 3), (3, 2, 1), (4, -3, 0)]:
        chi = 0.7
        direct = qnm.modes_cache(-2, ell, m, n)(a=chi)[0]
        assert abs(kerr.omega(ell, m, n, 1, chi) - direct) < 1e-8
        assert abs(kerr.omega(ell, m, n, 1, chi, Mf=0.9) - direct / 0.9) < 1e-8


def test_mirror_modes():
    w = kerr.omega(2, 2, 0, 1, 0.6)
    assert kerr.omega(2, -2, 0, -1, 0.6) == pytest.approx(-np.conj(w))
    mu = kerr.mu(3, 2, 2, 2, 0, 1, 0.6)
    assert kerr.mu(3, -2, 2, -2, 0, -1, 0.6) == pytest.approx((-1) ** 5 * np.conj(mu))
    assert kerr.mu(3, 1, 2, 2, 0, 1, 0.6) == 0


def test_spin_derivatives_match_finite_differences():
    chi, h = 0.65, 1e-6
    fd = (kerr.omega(2, 2, 1, 1, chi + h) - kerr.omega(2, 2, 1, 1, chi - h)) / (2 * h)
    assert abs(kerr.domega_dchi(2, 2, 1, 1, chi) - fd) < 1e-6
    fd = (kerr.mu(3, 2, 2, 2, 0, 1, chi + h) - kerr.mu(3, 2, 2, 2, 0, 1, chi - h)) / (2 * h)
    assert abs(kerr.dmu_dchi(3, 2, 2, 2, 0, 1, chi) - fd) < 1e-6


def test_spin_out_of_range():
    with pytest.raises(ValueError):
        kerr.omega(2, 2, 0, 1, 1.2)


# Reference values from bgp_qnm_fits' C_mixing_coefficients.pkl (computed by direct numerical integration).
C_REFERENCE = {
    ((5, 4), (2, 2, 0, 1, 2, 2, 0, 1), 0.44): 0.045507 - 0.009149j,
    ((4, 4), (2, 2, 0, 1, 2, 2, 0, 1), 0.77): 0.994263,
    ((5, -4), (2, -2, 0, -1, 2, -2, 0, -1), 0.44): -0.045507 - 0.009149j,
    ((7, 6), (2, 2, 0, 1, 4, 4, 0, 1), 0.77): 0.110858 - 0.011226j,
    ((7, 6), (2, 2, 0, 1) * 3, 0.44): 0.044422 - 0.0091j,
    ((6, -6), (2, -2, 0, -1) * 3, 0.77): 0.994236,
}


@pytest.mark.parametrize("key", list(C_REFERENCE))
def test_C_prescription_matches_reference(key):
    sph, label, chi = key
    value = mixing.mixing_coefficient(sph, parse_mode(label), chi, "C")
    assert abs(value - C_REFERENCE[key]) < 2e-6


def test_C_prescription_reduces_to_linear_mixing():
    # A "quadratic" (2,1,0)x(...) is not linear, but the C machinery applied to a linear frequency must reproduce mu.
    from bayrnr.mixing import _spheroidal_coefficients

    chi = 0.69
    w = kerr.omega(2, 2, 0, 1, chi)
    coeffs = _spheroidal_coefficients(2, 2, chi * w, 30)
    assert abs(coeffs[1] - kerr.mu(3, 2, 2, 2, 0, 1, chi)) < 1e-8


def test_unsupported_cubic_mixing_raises():
    mode = parse_mode((2, 2, 0, 1, 2, 2, 1, 1, 2, 2, 0, 1))
    with pytest.raises(NotImplementedError):
        mixing.mixing_coefficient((6, 6), mode, 0.7)
    # other m is genuinely zero, not "unavailable"
    assert mixing.mixing_coefficient((2, 2), mode, 0.7) == 0


def test_B_and_D_prescriptions_run():
    mode = parse_mode((2, 2, 0, 1, 2, 2, 0, 1))
    for p in ("BI", "BII", "D"):
        assert np.isfinite(mixing.mixing_coefficient((4, 4), mode, 0.7, p))
    with pytest.raises(NotImplementedError):
        mixing.mixing_coefficient((6, 6), parse_mode((2, 2, 0, 1) * 3), 0.7, "D")


def test_mode_parsing():
    assert parse_mode((2, 2, 0, 1)).kind == "qnm"
    assert parse_mode((2, 2, 0, 1, 3, 3, 0, 1)).ell_m == (5, 5)
    assert parse_mode((4, 4)).kind == "constant"
    custom = parse_mode((2, 2, 0.5, -0.1))
    assert custom.kind == "custom" and custom.custom_omega == 0.5 - 0.1j
    assert len(parse_modes([(2, 2, n, 1) for n in np.arange(3)])) == 3
    for bad in [(2, 3, 0, 1), (2, 2, 0, 2), (1, 0, 0, 1), (2, 2, "DW"), (2, 2, 0)]:
        with pytest.raises(ValueError):
            parse_mode(bad)
    with pytest.raises(ValueError):
        parse_modes([(2, 2, 0, 1), (2, 2, 0, 1)])
