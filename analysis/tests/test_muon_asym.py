import numpy as np, pytest
from units import GF, MMU, ME
import muon_asym as ma

@pytest.mark.parametrize("T,xi", [(20, 0.1), (10, 0.5), (5, 1.3), (3, -0.7)])
def test_fd_vs_series(T, xi):
    """Two routes for the muon asymmetry: direct FD integral vs Bessel series (route independence)."""
    a = ma.dn_fermion_fd(MMU, T, xi); b = ma.dn_fermion_series(MMU, T, xi)
    assert abs(a / b - 1) < 1e-8

def test_massless_limit():
    """m -> 0: Dn = g T^3 (xi + xi^3/pi^2)/6 exactly."""
    for xi in [0.01, 0.3, 2.0]:
        assert abs(ma.dn_fermion_fd(1e-9, 1.0, xi) / (2 * (xi + xi**3 / np.pi**2) / 6) - 1) < 1e-8

def test_zero_asym():
    assert ma.dn_fermion_fd(MMU, 10.0, 0.0) == 0.0
    dne, dnm, xe, xm = ma.charged_asymmetries(10.0, 0.2, 0.2)
    assert abs(dnm) < 1e-14 and abs(dne) < 1e-14

def test_neutrality_and_equilibrium():
    for T in [20, 10, 6]:
        dne, dnm, xe, xm = ma.charged_asymmetries(T, 0.0, 0.5)
        assert abs(dne + dnm) < 1e-10 * abs(dnm)
        assert abs((xm - xe) - 0.5) < 1e-12            # mu_mu - mu_e = mu_numu - mu_nue
        assert dnm > 0 and dne < 0                     # excess nu_mu -> excess mu^- -> e^- deficit

def test_mb_accuracy():
    """MB is the k=1 term; its error is O(e^{-m/T}) relative."""
    T = 20.0; a = ma.dn_fermion_fd(MMU, T, 0.5); b = ma.dn_muon_mb(T, 0.5)
    assert abs(b / a - 1) < 2 * np.exp(-MMU / T)

def test_muon_share_20MeV():
    """Muon share of L_mu at 20 MeV ~ 9% for small xi."""
    T = 20.0; xi = 1e-3
    dne, dnm, _, _ = ma.charged_asymmetries(T, 0.0, xi)
    share = dnm / (dnm + ma.dn_nu(T, xi))
    assert 0.10 < share < 0.115   # exact FD: 10.8% (snapshot quoted ~9%, MB estimate)

def test_rho_plus_p_massless():
    assert abs(ma.rho_plus_p(1e-8, 1.0) / (7 * np.pi**2 / 45) - 1) < 1e-6   # alternating series truncated at k=59

def test_snapshot_table_C():
    """lambda_mu/omega31 at 10 MeV for xi_mu=0.03 (xi_e=0) ~ 3.1e3 (SM Table SI); omega31 = dm31^2/(2*3.15 T)."""
    T = 10.0; dm31 = 2.5e-15
    Vee, Vmm = ma.V_lep(T, 0.0, 0.03)
    om = dm31 / (2 * 3.15 * T)
    assert 2.5e3 < Vmm / om < 3.8e3
