"""01 — Scales of the muon asymmetry potential (SM Table SI).
Compares sqrt2 G_F Dn_mu with the atmospheric vacuum frequency omega_31 = dm31^2/(2<E>), <E> = 3.15 T, for xi_e = 0 and several xi_mu,
and the CP-even thermal mu and e+- potentials and the Hubble rate with omega_31, at T = 20 to 4 MeV. Also gives the muon share of L_mu.
Units: T in MeV, ratios dimensionless.
Output: analysis/output/01_X1_scales.txt
Run: python 01_X1_scales.py"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from units import GF, MW, MMU, ME, HBAR_MEV_S, hubble_rad
import muon_asym as ma
CFG = dict(dm31=2.534e-15, Eavg_over_T=3.15, xis=[0.003, 0.03, 0.24, 2.07], Ts=[20, 15, 12, 10, 8, 6, 5, 4])
out = open(os.path.join(os.path.dirname(__file__), "..", "output", "01_X1_scales.txt"), "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.write(s + "\n")
P("# config", CFG)
P("# (1) lambda_mu/omega31 with xi_e=0 (electrophobic), omega31 = dm31/(2 <E>)")
P("xi_mu  " + " ".join(f"T={T:>4}" for T in CFG["Ts"]))
for xi in CFG["xis"]:
    row = []
    for T in CFG["Ts"]:
        Vee, Vmm = ma.V_lep(T, 0.0, xi); om = CFG["dm31"] / (2 * CFG["Eavg_over_T"] * T); row.append(Vmm / om)
    P(f"{xi:6.3f} " + " ".join(f"{r:8.2e}" for r in row))
P("# (2) CP-even thermal mu term V_th,mu(<p>) = 8 sqrt2 GF <p> (rho+P)_mu/(3 MW^2)... compared with omega31; and e term")
for T in CFG["Ts"]:
    p = CFG["Eavg_over_T"] * T
    Vmu = 2 * np.sqrt(2) * GF * p * ma.rho_plus_p(MMU, T) / MW**2   # COFLASY normalisation: 2 sqrt2 GF p (rho+P)/MW^2 (rho+P incl. 4 dof)
    Ve = 2 * np.sqrt(2) * GF * p * ma.rho_plus_p(ME, T) / MW**2
    om = CFG["dm31"] / (2 * p)
    P(f"T={T:5.1f}  Vth_mu/om={Vmu/om:9.3e}  Vth_e/om={Ve/om:9.3e}  H/om={hubble_rad(T)/om:9.3e}")
P("# (3) muon share of L_mu and electron offset, xi_e=0, xi_mu=0.1")
for T in CFG["Ts"]:
    dne, dnm, xe, xm = ma.charged_asymmetries(T, 0.0, 0.1)
    P(f"T={T:5.1f}  Dn_mu/Dn_numu={dnm/ma.dn_nu(T,0.1):9.3e}  x_e={xe:9.3e}  MB/FD={ma.dn_muon_mb(T, xm)/dnm:7.4f}")
P("# (4) equilibrium rates: muon decay (rest) and thermal-average time dilation <m/E> vs H")
Gmu = GF**2 * MMU**5 / (192 * np.pi**3)
for T in [10, 6, 5, 4, 3]:
    from scipy.special import kn
    z = MMU / T; dil = kn(1, z) / kn(2, z)
    P(f"T={T}  Gamma_mu<m/E>/H = {Gmu*dil/hubble_rad(T):9.3e}   Gamma_mu/H [per muon]")
P("# (5) unlocking estimate: T where lambda_mu = omega31*S/D with S/D=1 (rough; xi_e=0)")
from scipy.optimize import brentq
for xi in CFG["xis"]:
    f = lambda T: np.log(ma.V_lep(T, 0.0, xi)[1] / (CFG["dm31"] / (2 * CFG["Eavg_over_T"] * T)))
    P(f"xi_mu={xi}: T_unlock ~ {brentq(f, 2.5, 20):.2f} MeV")
out.close()
