"""96 — Physical lepton asymmetries above T = 10 MeV for given initial degeneracies, and the muon equilibration rate (SM Sec. I and II).
Solves, at a common temperature T, chemical equilibrium of mu^- <-> e^- nubar_e nu_mu (mu_mu - mu_e = mu_numu - mu_nue, Letter Eq. (1)),
charge neutrality Dn_e + Dn_mu = 0 (baryons neglected), conservation of L_e = 0 (nu_e plus electrons) and of L_mu (nu_mu plus muons).
Exact Fermi-Dirac number densities for e and mu (src/muon_asym.py dn_fermion_fd), one-helicity massless neutrinos (xi + xi^3/pi^2) T^3/6.
The initial degeneracy xi0 defines L_mu through SM Eq. (S1) with g_*s = 10.75, so the total mu-flavor asymmetry per T^3 at temperature T is
(xi0 + xi0^3/pi^2)/6 x g_*s(T)/10.75 when the entropy of the muons is included (convention of the SM), or x 1 with g_*s = 10.75.
Reported: muon share of L_mu, nu_mu degeneracy deficit 1 - xi_numu/xi0, xi_nue/xi_numu, and the excess of xi0 over the physical
xi_numu - xi_nue that enters Delta n_mu (SM Sec. I: 10%, 6%, 0.11, 20% at T = 20 MeV and 1.2% at T = 12 MeV; 10% deficit with 10.75).
Also: the muon decay rate, time dilated by K_1/K_2, over H and over H m_mu/T, the rate at which the equilibrium Delta n_mu changes
(SM Sec. II: more than 500 at T = 5 to 10 MeV). H for g_* = 10.75 (src/crossing.py hubble). Units: MeV.
Output: analysis/output/96_initial_equilibrium.txt
Run: python 96_initial_equilibrium.py"""
import os, sys
import numpy as np
from scipy.optimize import fsolve
from scipy.special import kn
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(B, "src"))
from muon_asym import dn_fermion_fd, rho_plus_p
from units import ME, MMU, HBAR_MEV_S
from crossing import hubble

CFG = dict(xi0=(0.065, 0.68), T=(20.0, 12.0, 10.0), T_rate=(10.0, 5.0), tau_mu_s=2.1969811e-6, gs_ref=10.75)


def dnu(x):
    """(n - nbar)/T^3 of one massless neutrino flavor, one helicity."""
    return (x + x**3 / np.pi**2) / 6.0


def gstar_s(T):
    """g_*s at T [MeV]: photons, three neutrino flavors, e+- and mu+- (exact, from (rho + P)/T)."""
    s = 2 * np.pi**2 / 45 * (2 + 5.25) * T**3 + (rho_plus_p(ME, T) + rho_plus_p(MMU, T)) / T
    return s / (2 * np.pi**2 / 45 * T**3)


def solve(T, xi0, muon_entropy):
    tot = dnu(xi0) * (gstar_s(T) / CFG["gs_ref"] if muon_entropy else 1.0)
    def eqs(v):
        x_nue, x_numu, x_e = v
        dne = dn_fermion_fd(ME, T, x_e) / T**3; dnm = dn_fermion_fd(MMU, T, x_e + x_numu - x_nue) / T**3
        return [dne + dnm, dnu(x_nue) + dne, dnu(x_numu) + dnm - tot]
    x_nue, x_numu, x_e = fsolve(eqs, [0.0, xi0, 0.0], xtol=1e-13)
    res = max(abs(r) for r in eqs([x_nue, x_numu, x_e])) / tot
    dnm = dn_fermion_fd(MMU, T, x_e + x_numu - x_nue) / T**3
    return dict(share=dnm / tot, deficit=1 - x_numu / xi0, ratio=x_nue / x_numu, excess=xi0 / (x_numu - x_nue) - 1, res=res)


if __name__ == "__main__":
    out = ["# " + __doc__.splitlines()[0],
           "# xi0  T[MeV]  entropy        g_*s(T)  muon share  nu_mu deficit  xi_nue/xi_numu  excess of xi0 over xi_numu-xi_nue  rel. residual"]
    for xi0 in CFG["xi0"]:
        for T in CFG["T"]:
            for me in (True, False):
                r = solve(T, xi0, me)
                out.append(f"{xi0:5.3f}  {T:5.1f}  {'with muons ' if me else 'g_*s=10.75'}  {gstar_s(T):7.3f}  {100*r['share']:8.3f}%  "
                           f"{100*r['deficit']:10.3f}%  {r['ratio']:+12.4f}  {100*r['excess']:12.3f}%  {r['res']:.1e}")
    gam = HBAR_MEV_S / CFG["tau_mu_s"]
    out.append("# muon decay rate Gamma_mu K1/K2 over H and over H m_mu/T (H for g_* = 10.75)")
    for T in CFG["T_rate"]:
        g = gam * kn(1, MMU / T) / kn(2, MMU / T); H = hubble(T, [0.0, 0.0, 0.0])
        out.append(f"T = {T:4.1f} MeV: Gamma/H = {g/H:.3e}   Gamma/(H m_mu/T) = {g/(H*MMU/T):.3e}")
    p = os.path.join(B, "output", "96_initial_equilibrium.txt"); open(p, "w").write("\n".join(out) + "\n"); print("\n".join(out))
