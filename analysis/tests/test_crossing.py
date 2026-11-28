"""Tests of src/crossing.py (collisionless crossing model)."""
import os, sys
import numpy as np
from scipy.integrate import quad
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import crossing as cr
from units import GF, MMU

PAR = dict(th12=0.587, th13=0.148, th23=0.831, dm21=7.53e-17, dm31=2.534e-15)


def _fd(x, xi):
    return 1.0 / (np.exp(x - xi) + 1.0)


def test_parameters_match_production_codes():
    import mqke
    assert (PAR["th12"], PAR["th13"], PAR["dm21"]) == (mqke.TH12, mqke.TH13, mqke.DM21)
    assert (PAR["th23"], PAR["dm31"]) == (mqke.HIER["NH"]["th23"], mqke.HIER["NH"]["dm31"])
    assert np.allclose(cr.pmns_real(0.587, 0.148, 0.831), mqke.pmns(0.587, 0.148, 0.831))


def test_fermi_integrals_X12_1_to_3():
    for xi in (0.03, 0.3, 1.2):
        I1 = quad(lambda x: x * (_fd(x, xi) + _fd(x, -xi)), 0, 80, epsabs=0, epsrel=1e-12)[0] / (2 * np.pi**2)
        assert abs(I1 - (np.pi**2 / 6 + xi**2 / 2) / (2 * np.pi**2)) < 1e-11
        I2 = quad(lambda x: x**3 * (_fd(x, xi) + _fd(x, -xi)), 0, 80, epsabs=0, epsrel=1e-12)[0] / (2 * np.pi**2)
        assert abs(I2 / (7 * np.pi**2 / 120 * (1 + 30 / 7 * (xi / np.pi) ** 2 + 15 / 7 * (xi / np.pi) ** 4)) - 1) < 1e-10
        I3 = quad(lambda x: x**2 * (_fd(x, xi) - _fd(x, -xi)), 0, 80, epsabs=0, epsrel=1e-12)[0] / (2 * np.pi**2)
        assert abs(I3 / cr.dnu(xi) - 1) < 1e-10
        assert abs(cr.xi_of(cr.dnu(xi)) - xi) < 1e-13


def test_muon_series_vs_quadrature():
    for T, eta in ((20.0, 0.1), (8.0, 0.065), (5.0, 0.7)):
        z = MMU / T
        q = quad(lambda y: y * y * (_fd(np.sqrt(y * y + z * z), eta) - _fd(np.sqrt(y * y + z * z), -eta)), 0, z + 80,
                 epsabs=0, epsrel=1e-12, limit=200)[0] * 2 / (2 * np.pi**2) * T**3
        assert abs(cr.dn_muon(T, eta) / q - 1) < 1e-9


def test_paper_table_scales():
    # SM Table SI: sqrt2 G_F Dn_mu / omega_31 (omega_31 = dm31/(2*3.15 T)) for xi_e = 0, and Dn_mu/Dn_numu at small xi
    w31 = lambda T: PAR["dm31"] / (2 * 3.15 * T)
    for T, ref in ((10.0, 3e3), (8.0, 130.0), (6.0, 0.7)):
        r = np.sqrt(2) * GF * cr.dn_muon(T, 0.03) / w31(T)
        assert 0.6 < r / ref < 1.5, (T, r)
    for T, ref in ((12.0, 7e-3), (8.0, 2e-4), (6.0, 3e-6)):
        s = cr.dn_muon(T, 1e-4) / (T**3 * cr.dnu(1e-4))
        assert 0.6 < s / ref < 1.5, (T, s)


def test_spectrum_conserved_and_cp_symmetry_without_Hlep():
    m = cr.Crossing(PAR, lep=0.0, bary=0.0)
    a = m.run([0.0, 0.554, -0.554], T_start=6.0, T_end=1.4, rtol=1e-9, atol=1e-13, nwin=2000)
    b = m.run([0.0, -0.554, 0.554], T_start=6.0, T_end=1.4, rtol=1e-9, atol=1e-13, nwin=2000)
    assert a["spec_err"] < 1e-7 and a["herm_err"] < 1e-10
    assert abs(a["xie_mass"] + b["xie_mass"]) < 1e-6 * abs(a["xie_mass"]) + 1e-12


def test_locking_with_Hlep():
    # with H_lep on, xi_e stays ~0 while the muons are abundant (8 -> 6.5 MeV)
    m = cr.Crossing(PAR, lep=1.0, bary=0.0)
    r = m.run([0.0, -0.065, 0.065], T_start=8.0, T_end=6.4, T_read=6.5, window=(6.55, 6.45), rtol=1e-9, atol=1e-14, nwin=2000)
    assert abs(r["xie_inst"]) < 3e-3 * 0.065
