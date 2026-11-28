"""Residual charged-lepton asymmetries in mu <-> e nu nubar chemical equilibrium and the CP-odd potential H_lep.

Units: MeV, number densities in MeV^3.
Validity: T between ~1 and ~30 MeV (pions neglected, T << m_pi), muons in kinetic and chemical equilibrium
(Gamma_mu-decay, Gamma(nu_mu e -> mu nu_e) >> H), baryon asymmetry neglected (eta_B ~ 6e-10).
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import kn
from scipy.optimize import brentq
from units import GF, ME, MMU

def dn_fermion_fd(m, T, xi, g=2):
    """Exact net number density n - nbar of a fermion with mass m, temperature T, degeneracy xi = mu/T.
    Dn = g/(2 pi^2) int_0^inf p^2 [f(E - xi T) - f(E + xi T)] dp,  f(x) = 1/(e^{x/T}+1).  [MeV^3]"""
    def integrand(y):
        E = np.sqrt(y * y + (m / T) ** 2)
        a, b = E - xi, E + xi
        return y * y * (1.0 / (np.exp(min(a, 700.0)) + 1.0) - 1.0 / (np.exp(min(b, 700.0)) + 1.0))
    ymax = 50.0 + abs(xi) + 0.0 * m / T
    val, _ = quad(integrand, 0.0, ymax, limit=400, epsabs=0, epsrel=1e-11)
    return g / (2 * np.pi**2) * val * T**3

def dn_fermion_series(m, T, xi, g=2, kmax=40):
    """Same quantity by the Bessel series valid for m/T > |xi| :
    Dn = g m^2 T / pi^2 sum_k (-1)^{k+1} sinh(k xi) K_2(k m/T) / k.  k=1 is the Maxwell-Boltzmann limit."""
    z = m / T
    s = sum((-1) ** (k + 1) * np.sinh(k * xi) * kn(2, k * z) / k for k in range(1, kmax + 1))
    return g * m * m * T / np.pi**2 * s

def dn_muon_mb(T, delta, g=2):
    """Maxwell-Boltzmann muon asymmetry (k=1 term): 2 g m^2 T K2(m/T) sinh(delta)/(2 pi^2). [MeV^3]"""
    return dn_fermion_series(MMU, T, delta, g=g, kmax=1)

def dn_nu(T, xi):
    """Net number density of one neutrino flavour (one helicity, massless FD): T^3 (xi + xi^3/pi^2)/6. [MeV^3]"""
    return T**3 * (xi + xi**3 / np.pi**2) / 6.0

def charged_asymmetries(T, xi_nue, xi_numu, Tnu=None, nB_over_T3=0.0):
    """Solve mu-e chemical equilibrium + charge neutrality.
    mu_mu - mu_e = mu_numu - mu_nue  (mu^- <-> e^- nubar_e nu_mu), Dn_e + Dn_mu = n_p (~0).
    Returns (Dn_e, Dn_mu, x_e, x_mu) with x = mu/T for the charged leptons at photon temperature T."""
    Tnu = T if Tnu is None else Tnu
    d = (xi_numu - xi_nue) * Tnu / T
    def q(xe):
        return dn_fermion_fd(ME, T, xe) + dn_fermion_fd(MMU, T, d + xe) - nB_over_T3 * T**3
    # bracket: electron term dominates and is monotonic
    lo, hi = -abs(d) - 1.0, abs(d) + 1.0
    xe = brentq(q, lo, hi, xtol=1e-16, rtol=1e-14)
    return dn_fermion_fd(ME, T, xe), dn_fermion_fd(MMU, T, d + xe), xe, d + xe

def V_lep(T, xi_nue, xi_numu):
    """H_lep = sqrt2 G_F diag(Dn_e, Dn_mu, 0) ~= sqrt2 G_F Dn_mu diag(-1, +1, 0)  [MeV]. Returns (V_ee, V_mumu)."""
    dne, dnm, _, _ = charged_asymmetries(T, xi_nue, xi_numu)
    return np.sqrt(2) * GF * dne, np.sqrt(2) * GF * dnm

def rho_plus_p(m, T, g=4):
    """rho + P of particle + antiparticle (g = 4 for e or mu), mu = 0: g m^3 T K_3(m/T)/(2 pi^2) (MB k-sum, exact series). [MeV^4]"""
    z = m / T
    s = sum((-1) ** (k + 1) * kn(3, k * z) / k for k in range(1, 60))
    return g * m**3 * T * s / (2 * np.pi**2)
